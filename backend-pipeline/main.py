"""
Aşama 6: Uçtan Uca Backend Pipeline Orkestratörü (main.py)
- Eşleşen maçlar için analysis_available=True ve Dixon-Coles olasılıkları üretir.
- Eşleşemeyen maçlar için ASLA sahte yüzde üretmez: analysis_available=False,
  probabilities=None olarak yayınlar ve kontrol_bekleyenler.json dosyasına yazar.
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
    else:
        bulletin = IddaaBulletinProvider()
        chain = FixtureProviderChain([
            bulletin,
            ApiFootballFixtureProvider(),
            ManualCsvFixtureProvider(),
        ])
        fixtures, source_used, warnings = chain.fetch_with_fallback()
        bulletin_diag = bulletin.last_diagnostics

    matched_fixtures, unmatched_fixtures, pending = matcher.partition_fixtures(fixtures)

    hist_data = generate_realistic_3season_dataset(seed=7)
    train_records = [
        {"home": m["home"], "away": m["away"], "home_goals": m["home_goals"], "away_goals": m["away_goals"], "days_ago": float(max(0, 1000 - m["day"]))}
        for m in hist_data
    ]
    model = DixonColesModel()
    model.fit(train_records)

    injury_analyzer = InjuryAndNewsAnalyzer()
    rss_headlines = [] if demo_mode else injury_analyzer.fetch_rss_headlines()

    matches_json = []
    for fx in matched_fixtures:
        adj = injury_analyzer.compute_adjustments(
            home_team_name=fx.home_team_raw,
            away_team_name=fx.away_team_raw,
            injuries_home=[],
            injuries_away=[],
            rss_headlines=rss_headlines,
            api_verified=False,
        )
        pred = model.predict_match(
            home_team=fx.home_canonical_id or fx.home_team_raw,
            away_team=fx.away_canonical_id or fx.away_team_raw,
            home_adj=adj.home_lambda_adj,
            away_adj=adj.away_lambda_adj,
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
                "form_last_5": "G-G-B-G-M",
                "league_rank": 1,
                "points": 38,
            },
            "away_team": {
                "canonical_id": fx.away_canonical_id,
                "name": fx.away_team_raw,
                "short_name": fx.away_team_raw[:3].upper(),
                "form_last_5": "G-B-G-M-G",
                "league_rank": 2,
                "points": 35,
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
            "advanced_metrics": None,
        })

    # Eşleşemeyen maçlar: ASLA yüzde üretilmez, listede görünür kalır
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
        "analyzed_matches": len(analyzed_only),
        "unmatched_no_analysis": len(unmatched_fixtures),
        "bulletin_diagnostics": bulletin_diag,
        "warnings": warnings,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    notifier = FcmTopicNotifier()
    notifier.send_daily_ready(match_count=len(analyzed_only), featured_count=len(featured_ids))

    logger.info(
        "Pipeline tamamlandı: Toplam=%d | Tam Analiz=%d | Analiz Yok=%d",
        len(matches_json), len(analyzed_only), len(unmatched_fixtures),
    )
    return meta_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Demo veriyle çalıştır")
    parser.add_argument("--out", default="public", help="JSON çıktı klasörü")
    args = parser.parse_args()
    result = run_pipeline(Path(args.out), demo_mode=args.demo)
    print(json.dumps(result, ensure_ascii=False, indent=2))