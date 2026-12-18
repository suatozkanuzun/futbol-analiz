"""
Son 3 günün tamamlanan futbol maç skorlarını toplar ve public/results.json olarak yazar.
Kaynaklar:
1) API-Football /fixtures?date=YYYY-MM-DD (yalnızca FT/AET/PEN bitmiş maçlar; errors varsa sessizce atlar)
2) football-data.org /v4/matches?dateFrom=...&dateTo=...&status=FINISHED (tek istek, 12 büyük lig)
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)
TR_TZ = timezone(timedelta(hours=3))
FINISHED_AF_STATUSES = {"FT", "AET", "PEN"}


def fetch_and_save_results(output_dir: Path, days_back: int = 3) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add(home: str, away: str, hg: Any, ag: Any, date_str: str) -> None:
        if not home or not away or hg is None or ag is None:
            return
        try:
            h_g, a_g = int(hg), int(ag)
        except Exception:
            return
        key = (home.strip().lower(), away.strip().lower(), date_str)
        if key in seen_keys:
            return
        seen_keys.add(key)
        results.append({
            "home_name": home.strip(),
            "away_name": away.strip(),
            "home_goals": h_g,
            "away_goals": a_g,
            "date": date_str,
        })

    now_tr = datetime.now(TR_TZ)
    af_key = os.getenv("API_FOOTBALL_KEY", "").strip()
    fd_key = os.getenv("FOOTBALL_DATA_ORG_KEY", "").strip()

    # 1) API-Football: son N günün bitmiş maçları (dünya genelindeki ligler)
    if af_key:
        for delta in range(days_back + 1):
            d_str = (now_tr - timedelta(days=delta)).strftime("%Y-%m-%d")
            try:
                resp = requests.get(
                    "https://v3.football.api-sports.io/fixtures",
                    headers={"x-apisports-key": af_key},
                    params={"date": d_str},
                    timeout=15,
                )
                if resp.status_code != 200:
                    continue
                body = resp.json()
                if body.get("errors"):
                    logger.info("results_fetcher AF (%s) errors: %s", d_str, body.get("errors"))
                    continue
                for item in body.get("response", []):
                    st = (item.get("fixture", {}).get("status", {}).get("short") or "").upper()
                    if st not in FINISHED_AF_STATUSES:
                        continue
                    teams = item.get("teams", {})
                    goals = item.get("goals", {})
                    _add(
                        str(teams.get("home", {}).get("name", "")),
                        str(teams.get("away", {}).get("name", "")),
                        goals.get("home"),
                        goals.get("away"),
                        d_str,
                    )
            except Exception as exc:
                logger.warning("results_fetcher AF hatası (%s): %s", d_str, exc)

    # 2) football-data.org: tek istekte 12 büyük ligin son N günlük bitmiş maçları
    if fd_key:
        date_from = (now_tr - timedelta(days=days_back)).strftime("%Y-%m-%d")
        date_to = now_tr.strftime("%Y-%m-%d")
        try:
            resp = requests.get(
                "https://api.football-data.org/v4/matches",
                headers={"X-Auth-Token": fd_key},
                params={"dateFrom": date_from, "dateTo": date_to, "status": "FINISHED"},
                timeout=15,
            )
            if resp.status_code == 200:
                for m in resp.json().get("matches", []):
                    ft = m.get("score", {}).get("fullTime", {})
                    utc_date = str(m.get("utcDate", ""))[:10]
                    _add(
                        str(m.get("homeTeam", {}).get("name", "")),
                        str(m.get("awayTeam", {}).get("name", "")),
                        ft.get("home"),
                        ft.get("away"),
                        utc_date,
                    )
        except Exception as exc:
            logger.warning("results_fetcher FD hatası: %s", exc)

    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("results.json güncellendi: %d bitmiş maç sonucu yazıldı.", len(results))
    return len(results)
