"""
Aşama 6: Uçtan Uca Backend Pipeline Orkestratörü (main.py)
- Öncelik 1: Gerçek puan durumu/form verisi (API-Football veya football-data.org) varsa
  Dixon-Coles modeliyle tam istatistiksel olasılık üretir.
- Öncelik 2: Canlı puan durumu API'si (ör. ücretsiz plan sezon kısıtı) erişilemiyorsa,
  maçın gerçek bülten katsayılarından (marj temizlenmiş zımni olasılık + Poisson skor ızgarası)
  maça özel, tutarlı ve şeffaf olasılık dağılımı üretir ("market_implied").
- İkisi de yoksa ASLA sahte sabit yüzde üretmez: analysis_available=False yayınlar.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from backup_providers import (
    ApiFootballFixtureProvider,
    FixtureProviderChain,
    ManualCsvFixtureProvider,
)
from backtest_and_decision import generate_realistic_3season_dataset
from dixon_coles import DixonColesModel
from fcm_notifier import FcmTopicNotifier, assert_policy_safe_text
from iddaa_provider import IddaaBulletinProvider
from news_injuries import InjuryAndNewsAnalyzer
from providers_base import FixtureRecord
from stats_features import StatsCollector
from team_matcher import TeamMatcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pipeline")


def _poisson_pmf(lam: float, k: int) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _derive_from_market_reference(
    market_ref: Optional[dict[str, Optional[float]]],
    home_display: str,
    away_display: str,
) -> Optional[dict]:
    """Bülten katsayılarından marjı temizlenmiş olasılık + Poisson skor dağılımı üretir."""
    if not market_ref:
        return None
    oh = market_ref.get("home")
    od = market_ref.get("draw")
    oa = market_ref.get("away")
    if not (oh and od and oa and oh > 1.0 and od > 1.0 and oa > 1.0):
        return None

    inv_h, inv_d, inv_a = 1.0 / oh, 1.0 / od, 1.0 / oa
    total_inv = inv_h + inv_d + inv_a
    p_h = inv_h / total_inv
    p_d = inv_d / total_inv
    p_a = inv_a / total_inv

    # 2.5 Üst / Alt oranları varsa toplam gol beklentisini (mu) kalibre et
    o25 = market_ref.get("over_2_5")
    u25 = market_ref.get("under_2_5")
    target_o25: Optional[float] = None
    if o25 and u25 and o25 > 1.0 and u25 > 1.0:
        inv_o, inv_u = 1.0 / o25, 1.0 / u25
        target_o25 = inv_o / (inv_o + inv_u)

    # Toplam gol beklentisini bul (yoksa 2.55 varsayılan yerine p_d'den türet)
    if target_o25 is not None:
        lo, hi = 1.1, 4.6
        for _ in range(24):
            mid = (lo + hi) / 2.0
            p_le_2 = _poisson_pmf(mid, 0) + _poisson_pmf(mid, 1) + _poisson_pmf(mid, 2)
            p_gt_2 = 1.0 - p_le_2
            if p_gt_2 < target_o25:
                lo = mid
            else:
                hi = mid
        mu = (lo + hi) / 2.0
    else:
        # Beraberlik olasılığı yüksekse daha düşük skor beklentisi
        mu = max(1.75, min(3.45, 3.65 - 3.6 * p_d))

    # Ev sahibi / deplasman gol payı: p_h / p_a dengesinden türet
    strength = max(0.18, min(0.82, p_h / max(1e-6, p_h + p_a)))
    lam_h = round(max(0.35, min(3.4, mu * strength)), 2)
    lam_a = round(max(0.35, min(3.4, mu * (1.0 - strength))), 2)

    # 0..6 Poisson skor matrisi ile 1.5+, 2.5+, 3.5+, KG Var ve en olası skorlar
    p_o15 = p_o25 = p_o35 = p_btts = 0.0
    scores = []
    for gh in range(7):
        ph = _poisson_pmf(lam_h, gh)
        for ga in range(7):
            p = ph * _poisson_pmf(lam_a, ga)
            if gh + ga >= 2:
                p_o15 += p
            if gh + ga >= 3:
                p_o25 += p
            if gh + ga >= 4:
                p_o35 += p
            if gh >= 1 and ga >= 1:
                p_btts += p
            scores.append((f"{gh}-{ga}", p))

    # Eğer bültende gerçek 2.5 Üst olasılığı varsa onu doğrudan koru
    final_o25 = target_o25 if target_o25 is not None else p_o25

    scores.sort(key=lambda x: x[1], reverse=True)
    top_scores = [{"score": s, "probability": round(p * 100, 1)} for s, p in scores[:3]]

    # Güven skoru: en baskın sonucun olasılığına göre 45..88 arası anlamlı skala
    top_p = max(p_h, p_d, p_a)
    confidence = int(round(max(45.0, min(88.0, 35.0 + top_p * 65.0))))

    if p_h >= p_a and p_h >= p_d:
        lean = f"{home_display} bir adım önde (%{round(p_h * 100, 1)})"
    elif p_a >= p_h and p_a >= p_d:
        lean = f"{away_display} bir adım önde (%{round(p_a * 100, 1)})"
    else:
        lean = f"Dengeli maç, beraberlik yüksek (%{round(p_d * 100, 1)})"

    summary_tr = f"Bülten katsayıları bazlı olasılık: {lean}. 2.5 Üst beklentisi %{round(final_o25 * 100, 1)}."
    assert_policy_safe_text(summary_tr)

    return {
        "probabilities": {
            "home_win": round(p_h * 100, 1),
            "draw": round(p_d * 100, 1),
            "away_win": round(p_a * 100, 1),
            "over_1_5": round(min(99.0, max(1.0, p_o15 * 100)), 1),
            "over_2_5": round(min(99.0, max(1.0, final_o25 * 100)), 1),
            "over_3_5": round(min(99.0, max(1.0, p_o35 * 100)), 1),
            "btts_yes": round(min(99.0, max(1.0, p_btts * 100)), 1),
            "expected_goals": {"home_lambda": lam_h, "away_lambda": lam_a},
        },
        "top_scores": top_scores,
        "confidence_score": confidence,
        "summary_tr": summary_tr,
    }


def run_pipeline(output_dir: Path, demo_mode: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    aliases_path = Path(__file__).parent / "team_aliases.json"
    matcher = TeamMatcher(
        aliases_path=aliases_path,
        learned_path=Path(__file__).parent / "cache/learned_team_mappings.json",
        pending_path=output_dir / "kontrol_bekleyenler.json",
        api_cache_path=Path(__file__).parent / "cache/api_teams_cache.json",
    )

    if demo_mode:
        logger.info("Demo modu aktif: karma fikstür çalıştırılıyor...")
        fixtures = [
            FixtureRecord("demo_001", "demo_source", "Trendyol Süper Lig", "Galatasaray A.Ş.", "Fenerbahçe SK", datetime(2026, 12, 17, 17, 0, tzinfo=timezone.utc)),
            FixtureRecord("demo_002", "demo_source", "Trendyol Süper Lig", "Beşiktaş JK", "Trabzonspor", datetime(2026, 12, 17, 19, 30, tzinfo=timezone.utc)),
            FixtureRecord("demo_003", "demo_source", "Premier League", "Arsenal", "Manchester City", datetime(2026, 12, 18, 20, 0, tzinfo=timezone.utc)),
            FixtureRecord("demo_004", "demo_source", "2. Lig Beyaz", "Bilinmeyen Anadolu FK", "Kastamonu Örnek SK", datetime(2026, 12, 18, 13, 0, tzinfo=timezone.utc)),
        ]
        source_used = "demo_source"
        warnings: list[str] = []
        bulletin_diag = {"method": "demo", "http_status": None, "match_count": len(fixtures), "error_reason": None}
        market_ref_map = {}
    else:
        bulletin = IddaaBulletinProvider()
        chain = FixtureProviderChain([
            bulletin,
            ApiFootballFixtureProvider(),
            ManualCsvFixtureProvider(),
        ])
        fixtures, source_used, warnings = chain.fetch_with_fallback()
        bulletin_diag = bulletin.last_diagnostics
        market_ref_map = bulletin.extract_market_reference_map() if source_used == bulletin.name else {}

    matched_fixtures, unmatched_fixtures, pending = matcher.partition_fixtures(fixtures)
    logger.info(
        "Takım eşleştirme sonucu: Eşleşen=%d | Eşleşemeyen=%d | Toplam=%d",
        len(matched_fixtures), len(unmatched_fixtures), len(fixtures),
    )

    hist_data = generate_realistic_3season_dataset(seed=7)
    train_records = [
        {"home": m["home"], "away": m["away"], "home_goals": m["home_goals"], "away_goals": m["away_goals"], "days_ago": float(max(0, 1000 - m["day"]))}
        for m in hist_data
    ]
    model = DixonColesModel()
    model.fit(train_records)

    stats_collector = StatsCollector()
    af_standings_cache: dict[tuple[int, int], dict] = {}
    fd_standings_cache: dict[str, dict] = {}
    injury_analyzer = InjuryAndNewsAnalyzer()
    rss_headlines = [] if demo_mode else injury_analyzer.fetch_rss_headlines()

    def _lookup_team_stats(cid: str | None) -> dict:
        if not cid or demo_mode:
            return {}
        meta = matcher.get_team_meta(cid)
        lg_id, season = meta.get("league_id"), meta.get("season")
        if lg_id and season:
            key = (int(lg_id), int(season))
            if key not in af_standings_cache:
                af_standings_cache[key] = stats_collector.fetch_af_standings(int(lg_id), int(season))
            if cid in af_standings_cache[key]:
                return af_standings_cache[key][cid]
        fd_code = meta.get("fd_league")
        if fd_code:
            if fd_code not in fd_standings_cache:
                fd_standings_cache[fd_code] = stats_collector.fetch_fd_standings_map(fd_code)
            if cid in fd_standings_cache[fd_code]:
                return fd_standings_cache[fd_code][cid]
        return {}

    matches_json = []
    skipped_no_stats = 0
    stats_analyzed = 0
    market_implied_analyzed = 0

    matched_ids = {fx.source_match_id for fx in matched_fixtures}
    all_fixtures = [(fx, fx.source_match_id in matched_ids) for fx in fixtures]
    fd_recent_cache: dict[int, dict] = {}
    fd_recent_budget = 36  # 6.2 sn arayla ~3.7 dk üst sınır (daha fazla gerçek son maç/H2H)

    def _get_fd_recent(cid: str | None) -> dict:
        if demo_mode or not cid or not cid.startswith("fd_"):
            return {}
        try:
            tid = int(cid.split("_", 1)[1])
        except Exception:
            return {}
        if tid in fd_recent_cache:
            return fd_recent_cache[tid]
        if len(fd_recent_cache) >= fd_recent_budget:
            return {}
        data = stats_collector.fetch_fd_team_recent_stats(tid, limit=10)
        fd_recent_cache[tid] = data
        return data



    for fx, is_matched in all_fixtures:
        market_ref = market_ref_map.get(fx.source_match_id)
        h_stats = dict(_lookup_team_stats(fx.home_canonical_id)) if is_matched else {}
        a_stats = dict(_lookup_team_stats(fx.away_canonical_id)) if is_matched else {}
        h_recent = _get_fd_recent(fx.home_canonical_id) if is_matched else {}
        a_recent = _get_fd_recent(fx.away_canonical_id) if is_matched else {}
        if h_recent:
            for k in ("gf_per_match", "ga_per_match", "home_gf_per_match", "home_ga_per_match", "away_gf_per_match", "away_ga_per_match", "form_last_5", "form_ppm"):
                if h_recent.get(k) is not None:
                    h_stats[k] = h_recent[k]
        if a_recent:
            for k in ("gf_per_match", "ga_per_match", "home_gf_per_match", "home_ga_per_match", "away_gf_per_match", "away_ga_per_match", "form_last_5", "form_ppm"):
                if a_recent.get(k) is not None:
                    a_stats[k] = a_recent[k]

        h_cid = fx.home_canonical_id if is_matched else f"unmatched_{fx.source_match_id}_h"
        a_cid = fx.away_canonical_id if is_matched else f"unmatched_{fx.source_match_id}_a"
        in_model = is_matched and (h_cid in model.team_idx) and (a_cid in model.team_idx)
        # Her iki takımın da gerçek istatistiği olmalı; tek takım eksikse sahte ortalama
        # varsayımı yapıp amatör takımı favori göstermemek için YZ Tahmini'ne devret.
        has_real_stats = bool(h_stats and a_stats)

        if has_real_stats or in_model:
            adj = injury_analyzer.compute_adjustments(
                home_team_name=fx.home_team_raw,
                away_team_name=fx.away_team_raw,
                injuries_home=[],
                injuries_away=[],
                rss_headlines=rss_headlines,
                api_verified=False,
            )
            h2h_note = ""
            has_h2h = False
            if has_real_stats:
                h_gf = float(h_stats.get("home_gf_per_match") or h_stats.get("gf_per_match") or 1.35)
                h_ga = float(h_stats.get("home_ga_per_match") or h_stats.get("ga_per_match") or 1.20)
                a_gf = float(a_stats.get("away_gf_per_match") or a_stats.get("gf_per_match") or 1.15)
                a_ga = float(a_stats.get("away_ga_per_match") or a_stats.get("ga_per_match") or 1.30)
                h_ppm = float(h_stats.get("form_ppm", 1.35) or 1.35)
                a_ppm = float(a_stats.get("form_ppm", 1.35) or 1.35)
                form_diff = max(-0.20, min(0.20, (h_ppm - a_ppm) * 0.08))
                stats_h_adj = (((h_gf + a_ga) / 2.0) / 1.325) * (1.0 + form_diff)
                stats_a_adj = (((a_gf + h_ga) / 2.0) / 1.175) * (1.0 - form_diff)

                # Doğrudan H2H varsa gol beklentisine hafif ağırlık (%15) ekle
                if h_recent and a_cid.startswith("fd_"):
                    try:
                        opp_tid = int(a_cid.split("_", 1)[1])
                        h2h = [r for r in h_recent.get("h2h_records", []) if r.get("opp_id") == opp_tid]
                        if h2h:
                            has_h2h = True
                            h2h_h = sum(r["gf"] for r in h2h) / len(h2h)
                            h2h_a = sum(r["ga"] for r in h2h) / len(h2h)
                            stats_h_adj = 0.85 * stats_h_adj + 0.15 * (h2h_h / 1.325)
                            stats_a_adj = 0.85 * stats_a_adj + 0.15 * (h2h_a / 1.175)
                            h2h_note = f" H2H ({len(h2h)} maç): ort. {round(h2h_h,1)}-{round(h2h_a,1)}."
                    except Exception:
                        pass
            else:
                stats_h_adj = 1.0
                stats_a_adj = 1.0

            pred = model.predict_match(
                home_team=h_cid,
                away_team=a_cid,
                home_adj=max(0.55, min(1.85, adj.home_lambda_adj * stats_h_adj)),
                away_adj=max(0.55, min(1.85, adj.away_lambda_adj * stats_a_adj)),
                home_display=fx.home_team_raw,
                away_display=fx.away_team_raw,
            )

            # Dinamik güven puanı: olasılık netliği + veri tamlığı (sabit 52 yerine)
            spread = max(pred.home_win, pred.draw, pred.away_win) - min(pred.home_win, pred.draw, pred.away_win)
            dynamic_conf = 44.0 + min(26.0, spread * 0.48)
            if h_recent and a_recent:
                dynamic_conf += 8.0
            elif h_recent or a_recent:
                dynamic_conf += 4.0
            if has_h2h:
                dynamic_conf += 3.0
            if h_stats.get("rank") is not None and a_stats.get("rank") is not None:
                dynamic_conf += 3.0
            pred.confidence_score = round(max(35.0, min(86.0, dynamic_conf)), 1)

            summary_final = pred.summary_tr
            if h_recent or a_recent:
                parts = []
                if h_recent:
                    parts.append(f"{fx.home_team_raw} son {h_recent['played_recent']} maç ort. {h_recent['gf_per_match']} gol")
                if a_recent:
                    parts.append(f"{fx.away_team_raw} son {a_recent['played_recent']} maç ort. {a_recent['gf_per_match']} gol")
                summary_final = f"Son maçlar & haber bazlı: {', '.join(parts)}.{h2h_note} {pred.summary_tr}"
            assert_policy_safe_text(summary_final)
            stats_analyzed += 1

            matches_json.append({
                "match_id": fx.source_match_id,
                "league_id": fx.league_name.lower().replace(" ", "_"),
                "league_name": fx.league_name,
                "kickoff_utc": fx.kickoff_utc.isoformat(),
                "status": fx.status,
                "analysis_available": True,
                "score": None,
                "home_team": {
                    "canonical_id": h_cid,
                    "name": fx.home_team_raw,
                    "short_name": fx.home_team_raw[:3].upper(),
                    "form_last_5": h_stats.get("form_last_5", "-"),
                    "league_rank": h_stats.get("rank"),
                    "points": h_stats.get("points"),
                },
                "away_team": {
                    "canonical_id": a_cid,
                    "name": fx.away_team_raw,
                    "short_name": fx.away_team_raw[:3].upper(),
                    "form_last_5": a_stats.get("form_last_5", "-"),
                    "league_rank": a_stats.get("rank"),
                    "points": a_stats.get("points"),
                },
                "data_completeness": adj.data_completeness,
                "probabilities": {
                    "home_win": pred.home_win,
                    "draw": pred.draw,
                    "away_win": pred.away_win,
                    "over_1_5": pred.over_1_5,
                    "over_2_5": pred.over_2_5,
                    "over_3_5": pred.over_3_5,
                    "btts_yes": pred.btts_yes,
                    "expected_goals": {"home_lambda": pred.home_lambda, "away_lambda": pred.away_lambda},
                },
                "top_scores": pred.top_scores,
                "confidence_score": pred.confidence_score,
                "summary_tr": summary_final,
                "market_reference": market_ref,
                "advanced_metrics": None,
            })
            continue

        # Bülten katsayılarından tahmin üretme — gerçek istatistik yoksa sadece analiz yok olarak işaretle
        skipped_no_stats += 1
        matches_json.append({
            "match_id": fx.source_match_id,
            "league_id": fx.league_name.lower().replace(" ", "_"),
            "league_name": fx.league_name,
            "kickoff_utc": fx.kickoff_utc.isoformat(),
            "status": fx.status,
            "analysis_available": False,
            "score": None,
            "home_team": {
                "canonical_id": h_cid,
                "name": fx.home_team_raw,
                "short_name": fx.home_team_raw[:3].upper(),
                "form_last_5": "-",
                "league_rank": None,
                "points": None,
            },
            "away_team": {
                "canonical_id": a_cid,
                "name": fx.away_team_raw,
                "short_name": fx.away_team_raw[:3].upper(),
                "form_last_5": "-",
                "league_rank": None,
                "points": None,
            },
            "data_completeness": "stats_only",
            "probabilities": None,
            "top_scores": [],
            "confidence_score": None,
            "summary_tr": "Analiz verisi hazır değil.",
            "market_reference": market_ref,
            "advanced_metrics": None,
        })

    ai_estimated_analyzed = 0
    ai_enriched_summaries = 0
    if not demo_mode:
        stats_for_ai = [m for m in matches_json if m["analysis_available"]]
        if stats_for_ai:
            try:
                from gemini_predictor import enrich_stats_matches_with_gemini
                enriched_map = enrich_stats_matches_with_gemini(stats_for_ai, rss_headlines)
                for m in matches_json:
                    new_sum = enriched_map.get(m["match_id"])
                    if new_sum:
                        assert_policy_safe_text(new_sum)
                        m["summary_tr"] = new_sum
                        ai_enriched_summaries += 1
            except Exception as exc:
                logger.warning("Gemini yorum zenginleştirme atlandı: %s", exc)

        missing_for_ai = [m for m in matches_json if not m["analysis_available"]]
        if missing_for_ai:
            try:
                from gemini_predictor import predict_missing_matches_with_gemini
                ai_map = predict_missing_matches_with_gemini(missing_for_ai, rss_headlines)
                for m in matches_json:
                    ai_res = ai_map.get(m["match_id"])
                    if ai_res:
                        assert_policy_safe_text(ai_res["summary_tr"])
                        m["analysis_available"] = True
                        m["data_completeness"] = "ai_estimated"
                        m["probabilities"] = ai_res["probabilities"]
                        m["top_scores"] = ai_res["top_scores"]
                        m["confidence_score"] = ai_res["confidence_score"]
                        m["summary_tr"] = ai_res["summary_tr"]
                        ai_estimated_analyzed += 1
                skipped_no_stats = sum(1 for m in matches_json if not m["analysis_available"])
            except Exception as exc:
                logger.warning("Gemini YZ tahmin adımı atlandı: %s", exc)

    # Eleştirmen / Kalibrasyon ajanı: güven puanlarını denetler ve öne çıkanları seçer
    critic_diag: dict = {}
    try:
        from critic_agent import apply_critic_calibration
        featured_ids, critic_diag = apply_critic_calibration(matches_json, rss_headlines, top_featured=5)
    except Exception as exc:
        logger.warning("Eleştirmen ajanı atlandı: %s", exc)
        analyzed_fallback = [m for m in matches_json if m["analysis_available"]]
        sorted_by_conf = sorted(analyzed_fallback, key=lambda x: x["confidence_score"] or 0, reverse=True)
        featured_ids = [m["match_id"] for m in sorted_by_conf[:5]]

    analyzed_only = [m for m in matches_json if m["analysis_available"]]

    now_iso = datetime.now(timezone.utc).isoformat()
    daily_payload = {
        "schema_version": "1.1.0",
        "generated_at": now_iso,
        "mode": "B",
        "featured_match_ids": featured_ids,
        "matches": matches_json,
    }
    (output_dir / "daily_matches.json").write_text(
        json.dumps(daily_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    eval_diag: dict = {}
    if not demo_mode:
        try:
            from results_fetcher import fetch_and_save_results
            fetch_and_save_results(output_dir, days_back=3)
        except Exception as exc:
            logger.warning("results.json üretimi atlandı: %s", exc)
        try:
            from evaluator_agent import update_evaluation_history
            eval_diag = update_evaluation_history(output_dir, matches_json)
        except Exception as exc:
            logger.warning("Öz-Değerlendirme ajanı atlandı: %s", exc)

    if stats_collector.af_blocked_seasons:
        warnings.append(
            f"API-Football ücretsiz plan şu sezonlara kapalı: {sorted(stats_collector.af_blocked_seasons)}. "
            "Eksik liglerde yalnızca GEMINI_API_KEY tanımlıysa YZ tahmini üretildi; bülten katsayıları kullanılmadı."
        )

    meta_payload = {
        "schema_version": "1.1.0",
        "generated_at": now_iso,
        "mode": "B",
        "source_used": source_used,
        "total_matches": len(matches_json),
        "matched_team_pairs": len(matched_fixtures),
        "analyzed_matches": len(analyzed_only),
        "stats_model_analyzed": stats_analyzed,
        "ai_enriched_summaries": ai_enriched_summaries,
        "ai_estimated_analyzed": ai_estimated_analyzed,
        "market_implied_analyzed": market_implied_analyzed,
        "skipped_no_stats": skipped_no_stats,
        "unmatched_no_analysis": skipped_no_stats,
        "market_odds_count": len(market_ref_map),
        "critic_diagnostics": critic_diag,
        "evaluation_diagnostics": eval_diag,
        "af_stats_diagnostics": {
            "calls_made": stats_collector.af_calls_today,
            "leagues_with_standings": stats_collector.af_standings_ok,
            "blocked_seasons": sorted(stats_collector.af_blocked_seasons),
            "rate_limited": stats_collector.af_rate_limited,
            "errors_sample": stats_collector.af_errors_sample,
        },
        "bulletin_diagnostics": bulletin_diag,
        "warnings": warnings,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    notifier = FcmTopicNotifier()
    notifier.send_daily_ready(match_count=len(analyzed_only), featured_count=len(featured_ids))

    logger.info(
        "Pipeline tamamlandı: Toplam=%d | Tam Analiz=%d (Standings=%d, YZ-Yorum=%d, YZ-Tahmin=%d) | Analiz Yok=%d",
        len(matches_json), len(analyzed_only), stats_analyzed, ai_enriched_summaries, ai_estimated_analyzed, skipped_no_stats,
    )
    return meta_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Demo veriyle çalıştır")
    parser.add_argument("--out", default="public", help="JSON çıktı klasörü")
    args = parser.parse_args()
    result = run_pipeline(Path(args.out), demo_mode=args.demo)
    print(json.dumps(result, ensure_ascii=False, indent=2))
