"""
Yedek (Fallback) Veri Sağlayıcıları ve Kaynak Zinciri Orkestratörü:
1) Birincil (IddaaBulletinProvider) başarısız olursa veya 0 maç dönerse otomatik API-Football'a geçer.
2) API-Football bugün ve yarın için fikstür çeker (günlük cache destekli).
3) API'ler de başarısızsa manuel CSV dosyasından (son çare) yükler.
4) Her kaynak geçişini loglar ve GitHub Actions uyarı özetine yazar.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import requests

from providers_base import FixtureProvider, FixtureRecord, OddsProvider, OddsRecord, ProviderError

logger = logging.getLogger(__name__)
TR_TZ = timezone(timedelta(hours=3))


class ApiFootballFixtureProvider(FixtureProvider):
    """Yedek Fikstür Kaynağı: API-Football v3 (Ücretsiz plan: 100 istek/gün, bugün ve yarın)."""

    BASE_URL = "https://v3.football.api-sports.io/fixtures"

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Path = Path("cache"),
        cache_ttl_seconds: int = 21600,
    ) -> None:
        self.api_key = api_key or os.getenv("API_FOOTBALL_KEY", "")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl_seconds = cache_ttl_seconds

    @property
    def name(self) -> str:
        return "api_football_backup"

    def fetch_fixtures(self) -> list[FixtureRecord]:
        if not self.api_key:
            raise ProviderError("API_FOOTBALL_KEY tanımlı değil.")

        now_tr = datetime.now(TR_TZ)
        dates = [now_tr.strftime("%Y-%m-%d"), (now_tr + timedelta(days=1)).strftime("%Y-%m-%d")]
        cache_file = self.cache_dir / f"apifootball_fixtures_{dates[0]}.json"

        if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) <= self.cache_ttl_seconds:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                return [
                    FixtureRecord(
                        source_match_id=r["source_match_id"],
                        source_name=self.name,
                        league_name=r["league_name"],
                        home_team_raw=r["home_team_raw"],
                        away_team_raw=r["away_team_raw"],
                        kickoff_utc=datetime.fromisoformat(r["kickoff_utc"]),
                        status=r.get("status", "SCHEDULED"),
                    )
                    for r in cached
                ]
            except Exception:
                pass

        headers = {"x-apisports-key": self.api_key}
        records: list[FixtureRecord] = []
        for date_str in dates:
            resp = requests.get(
                self.BASE_URL, headers=headers, params={"date": date_str}, timeout=15
            )
            if resp.status_code != 200:
                raise ProviderError(f"API-Football HTTP {resp.status_code} ({date_str})")

            remaining = resp.headers.get("x-ratelimit-requests-remaining")
            logger.info("API-Football (%s) kalan günlük istek: %s", date_str, remaining)

            for item in resp.json().get("response", []):
                fix = item.get("fixture", {})
                league = item.get("league", {})
                teams = item.get("teams", {})
                kickoff = datetime.fromisoformat(fix["date"].replace("Z", "+00:00"))
                records.append(
                    FixtureRecord(
                        source_match_id=str(fix["id"]),
                        source_name=self.name,
                        league_name=str(league.get("name", "Diğer")),
                        home_team_raw=str(teams["home"]["name"]),
                        away_team_raw=str(teams["away"]["name"]),
                        kickoff_utc=kickoff,
                        status=str(fix.get("status", {}).get("short", "SCHEDULED")),
                    )
                )
            time.sleep(1.0)

        if records:
            try:
                cache_file.write_text(
                    json.dumps(
                        [
                            {
                                "source_match_id": r.source_match_id,
                                "league_name": r.league_name,
                                "home_team_raw": r.home_team_raw,
                                "away_team_raw": r.away_team_raw,
                                "kickoff_utc": r.kickoff_utc.isoformat(),
                                "status": r.status,
                            }
                            for r in records
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
        return records


class TheOddsApiProvider(OddsProvider):
    """Yedek Oran Kaynağı (yalnızca dahili backtest için; kullanıcı JSON'ına yazılmaz)."""

    BASE_URL = "https://api.the-odds-api.com/v4/sports/soccer/odds"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("THE_ODDS_API_KEY", "")

    @property
    def name(self) -> str:
        return "the_odds_api_backup"

    def fetch_odds(self) -> dict[str, OddsRecord]:
        if not self.api_key:
            raise ProviderError("THE_ODDS_API_KEY tanımlı değil.")
        resp = requests.get(
            self.BASE_URL,
            params={"apiKey": self.api_key, "regions": "eu", "markets": "h2h"},
            timeout=15,
        )
        if resp.status_code != 200:
            raise ProviderError(f"The Odds API HTTP {resp.status_code}")

        odds_map: dict[str, OddsRecord] = {}
        for ev in resp.json():
            eid = str(ev["id"])
            h_odd = d_odd = a_odd = None
            bookmakers = ev.get("bookmakers", [])
            if bookmakers:
                markets = bookmakers[0].get("markets", [])
                for m in markets:
                    if m.get("key") == "h2h":
                        for o in m.get("outcomes", []):
                            if o["name"] == ev["home_team"]:
                                h_odd = float(o["price"])
                            elif o["name"] == ev["away_team"]:
                                a_odd = float(o["price"])
                            elif o["name"].lower() == "draw":
                                d_odd = float(o["price"])
            odds_map[eid] = OddsRecord(
                source_match_id=eid,
                source_name=self.name,
                home_odds=h_odd,
                draw_odds=d_odd,
                away_odds=a_odd,
            )
        return odds_map


class ManualCsvFixtureProvider(FixtureProvider):
    """Son Çare Kaynağı: Elle yüklenen CSV dosyasından maç listesi okur."""

    def __init__(self, csv_path: Path = Path("config/manual_fixtures.csv")) -> None:
        self.csv_path = csv_path

    @property
    def name(self) -> str:
        return "manual_csv_last_resort"

    def fetch_fixtures(self) -> list[FixtureRecord]:
        if not self.csv_path.exists():
            raise ProviderError(f"Manuel CSV bulunamadı: {self.csv_path}")

        records: list[FixtureRecord] = []
        with self.csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(
                    FixtureRecord(
                        source_match_id=row["match_id"].strip(),
                        source_name=self.name,
                        league_name=row["league_name"].strip(),
                        home_team_raw=row["home_team"].strip(),
                        away_team_raw=row["away_team"].strip(),
                        kickoff_utc=datetime.fromisoformat(
                            row["kickoff_utc"].strip().replace("Z", "+00:00")
                        ),
                    )
                )
        if not records:
            raise ProviderError("Manuel CSV dosyası boş.")
        return records


class FixtureProviderChain:
    """Sırayla sağlayıcıları dener, fallback durumunda uyarı loglar ve özet yazar."""

    def __init__(self, providers: list[FixtureProvider]) -> None:
        self.providers = providers

    def fetch_with_fallback(self) -> tuple[list[FixtureRecord], str, list[str]]:
        warnings: list[str] = []
        for idx, provider in enumerate(self.providers):
            try:
                fixtures = provider.fetch_fixtures()
                if fixtures:
                    if idx > 0:
                        msg = (
                            f"UYARI: Birincil kaynak başarısız olduğu/0 maç döndüğü için yedek kaynağa "
                            f"geçildi -> {provider.name} ({len(fixtures)} maç)"
                        )
                        logger.warning(msg)
                        warnings.append(msg)
                        self._write_github_alert(msg)
                    return fixtures, provider.name, warnings
                else:
                    msg = f"Kaynak 0 maç döndürdü [{provider.name}] -> sonraki yedeğe geçiliyor."
                    logger.warning(msg)
                    warnings.append(msg)
            except Exception as exc:
                err = f"Kaynak başarısız [{provider.name}]: {exc}"
                logger.warning(err)
                warnings.append(err)

        raise ProviderError("Tüm fikstür kaynakları başarısız oldu!")

    @staticmethod
    def _write_github_alert(message: str) -> None:
        summary_file = os.getenv("GITHUB_STEP_SUMMARY")
        if summary_file:
            with open(summary_file, "a", encoding="utf-8") as f:
                f.write(f"\n> **Veri Kaynağı Uyarısı:** {message}\n")
