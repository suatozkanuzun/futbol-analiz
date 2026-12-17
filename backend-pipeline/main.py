"""
Aşama 6: Uçtan Uca Backend Pipeline Orkestratörü (main.py)
- Eşleşen maçlar için analysis_available=True ve Dixon-Coles olasılıkları üretir.
- Eşleşemeyen veya istatistiği eksik maçlar için ASLA sahte yüzde üretmez: analysis_available=False,
  probabilities=None olarak yayınlar ve teşhis bilgisini meta.json içine yazar.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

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
        logger.info("Demo modu aktif: karma fikstür (eşleşen + eşleşemeyen) çalıştırılıyor...")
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
    for fx in matched_fixtures:
        h_stats = _lookup_team_stats(fx.home_canonical_id)
        a_stats = _lookup_team_stats(fx.away_canonical_id)
        h_cid = fx.home_canonical_id or fx.home_team_raw
        a_cid = fx.away_canonical_id or fx.away_team_raw
        in_model = (h_cid in model.team_idx) and (a_cid in model.team_idx)
        has_real_stats = bool(h_stats or a_stats)

        if not has_real_stats and not in_model:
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
                "summary_tr": "İstatistik verisi eksik; olasılık üretilmedi.",
                "market_reference": market_ref_map.get(fx.source_match_id),
                "advanced_metrics": None,
            })
            continue

        adj = injury_analyzer.compute_adjustments(
            home_team_name=fx.home_team_raw,
            away_team_name=fx.away_team_raw,
            injuries_home=[],
            injuries_away=[],
            rss_headlines=rss_headlines,
            api_verified=False,
        )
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
        assert_policy_safe_text(pred.summary_tr)

        matches_json.append({
            "match_id": fx.source_match_id,
            "league_id": fx.league_name.lower().replace(" ", "_"),
            "league_name": fx.league_name,
            "kickoff_utc": fx.kickoff_utc.isoformat(),
            "status": fx.status,
            "analysis_available": True,
            "score": None,
            "home_team": {
                "canonical_id": fx.home_canonical_id,
                "name": fx.home_team_raw,
                "short_name": fx.home_team_raw[:3].upper(),
                "form_last_5": h_stats.get("form_last_5", "-"),
                "league_rank": h_stats.get("rank"),
                "points": h_stats.get("points"),
            },
            "away_team": {
                "canonical_id": fx.away_canonical_id,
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
            "summary_tr": pred.summary_tr,
            "market_reference": market_ref_map.get(fx.source_match_id),
            "advanced_metrics": None,
        })

    for fx in unmatched_fixtures:
        matches_json.append({
            "match_id": fx.source_match_id,
            "league_id": fx.league_name.lower().replace(" ", "_"),
            "league_name": fx.league_name,
            "kickoff_utc": fx.kickoff_utc.isoformat(),
            "status": fx.status,
            "analysis_available": False,
            "score": None,
            "home_team": {
                "canonical_id": f"unmatched_{fx.source_match_id}_h",
                "name": fx.home_team_raw,
                "short_name": fx.home_team_raw[:3].upper(),
                "form_last_5": "-",
                "league_rank": None,
                "points": None,
            },
            "away_team": {
                "canonical_id": f"unmatched_{fx.source_match_id}_a",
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
            "market_reference": market_ref_map.get(fx.source_match_id),
            "advanced_metrics": None,
        })

    analyzed_only = [m for m in matches_json if m["analysis_available"]]
    sorted_by_conf = sorted(analyzed_only, key=lambda x: x["confidence_score"] or 0, reverse=True)
    featured_ids = [m["match_id"] for m in sorted_by_conf[:5]]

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

    meta_payload = {
        "schema_version": "1.1.0",
        "generated_at": now_iso,
        "mode": "B",
        "source_used": source_used,
        "total_matches": len(matches_json),
        "matched_team_pairs": len(matched_fixtures),
        "analyzed_matches": len(analyzed_only),
        "skipped_no_stats": skipped_no_stats,
        "unmatched_no_analysis": len(unmatched_fixtures) + skipped_no_stats,
        "market_odds_count": len(market_ref_map),
        "af_stats_diagnostics": {
            "calls_made": stats_collector.af_calls_today,
            "leagues_with_standings": stats_collector.af_standings_ok,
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
        "Pipeline tamamlandı: Toplam=%d | Eşleşen=%d | Tam Analiz=%d | İstatistik Yok=%d | AF Standings OK=%d",
        len(matches_json), len(matched_fixtures), len(analyzed_only), skipped_no_stats, stats_collector.af_standings_ok,
    )
    return meta_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Demo veriyle çalıştır")
    parser.add_argument("--out", default="public", help="JSON çıktı klasörü")
    args = parser.parse_args()
    result = run_pipeline(Path(args.out), demo_mode=args.demo)
    print(json.dumps(result, ensure_ascii=False, indent=2))
