"""
Takım Adı Eşleştirme Katmanı (Sahte ID Yok, Geniş Kapsam):
1) İstatistik API'lerinden (API-Football bugün/yarın tüm dünya fikstürü + football-data.org 12 lig)
   takım listelerini ve lig kimliklerini çeker, 24 saat cache'ler.
2) Bülten takım adlarını normalize edip API takım havuzuyla bulanık eşleştirme (fuzzy matching) yapar.
3) Güvenli eşleşmeleri kalıcı mapping dosyasına (learned_team_mappings.json) kaydeder.
4) Eşleşemeyen maçlar için ASLA sahte ID veya yüzde üretmez; bu maçları
   "kontrol_bekleyenler.json" dosyasına yazar ve analysis_available=False olarak ayırır.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

import requests

from providers_base import FixtureRecord

logger = logging.getLogger(__name__)

TR_TZ = timezone(timedelta(hours=3))
TR_CHAR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
STOP_WORDS = {
    "fk", "sk", "fc", "cf", "ac", "as", "sc", "afc", "bk", "jk", "ca", "cd",
    "ud", "sd", "rc", "ss", "us", "sv", "tsg", "vfb", "vfl", "bv", "spor", "kulubu",
}
DEFAULT_FD_LEAGUES = ["PL", "PD", "BL1", "SA", "FL1", "ELC", "DED", "PPL", "BSA", "CL", "EC", "WC"]


def normalize_team_name(name: str) -> str:
    cleaned = name.translate(TR_CHAR_MAP).lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t not in STOP_WORDS and not re.fullmatch(r"19\d\d|18\d\d", t)]
    return " ".join(tokens) if tokens else cleaned


class ApiTeamDirectory:
    """API-Football (tüm dünya ligleri) + football-data.org (12 lig) takım havuzunu 24 saat cache'ler."""

    def __init__(self, cache_path: Path = Path("cache/api_teams_cache.json"), ttl_seconds: int = 86400) -> None:
        self.cache_path = cache_path
        self.ttl_seconds = ttl_seconds
        self.fd_key = os.getenv("FOOTBALL_DATA_ORG_KEY", "").strip()
        self.af_key = os.getenv("API_FOOTBALL_KEY", "").strip()

    def load_teams(self) -> dict[str, dict[str, Any]]:
        """Dönüş: {canonical_id: {"names": [...], "league_id": int|None, "season": int|None}}"""
        if self.cache_path.exists() and (time.time() - self.cache_path.stat().st_mtime) < self.ttl_seconds:
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                # Eski liste formatıyla geriye dönük uyumluluk
                if raw and isinstance(next(iter(raw.values())), list):
                    return {k: {"names": v, "league_id": None, "season": None} for k, v in raw.items()}
                return raw
            except Exception:
                pass

        teams_map: dict[str, dict[str, Any]] = {}

        # 1) API-Football: Bugün ve yarının tüm dünya fikstürlerinden takım + lig havuzu (sadece 2 istek)
        if self.af_key:
            now_tr = datetime.now(TR_TZ)
            for delta in (0, 1):
                date_str = (now_tr + timedelta(days=delta)).strftime("%Y-%m-%d")
                try:
                    resp = requests.get(
                        "https://v3.football.api-sports.io/fixtures",
                        headers={"x-apisports-key": self.af_key},
                        params={"date": date_str},
                        timeout=15,
                    )
                    if resp.status_code == 200:
                        for item in resp.json().get("response", []):
                            lg = item.get("league", {})
                            lg_id = lg.get("id")
                            season = lg.get("season")
                            teams = item.get("teams", {})
                            for side in ("home", "away"):
                                t = teams.get(side, {})
                                tid = t.get("id")
                                tname = str(t.get("name", "")).strip()
                                if tid and tname:
                                    cid = f"af_{tid}"
                                    teams_map[cid] = {
                                        "names": [tname],
                                        "league_id": lg_id,
                                        "season": season,
                                        "fd_league": None,
                                    }
                except Exception as exc:
                    logger.warning("API-Football takım havuzu hatası (%s): %s", date_str, exc)

        # 2) football-data.org: 12 ana lig takım listesi
        if self.fd_key:
            for code in DEFAULT_FD_LEAGUES:
                try:
                    resp = requests.get(
                        f"https://api.football-data.org/v4/competitions/{code}/teams",
                        headers={"X-Auth-Token": self.fd_key},
                        timeout=12,
                    )
                    if resp.status_code == 200:
                        for t in resp.json().get("teams", []):
                            cid = f"fd_{t['id']}"
                            names = [
                                str(t.get("name", "")),
                                str(t.get("shortName", "")),
                                str(t.get("tla", "")),
                            ]
                            if cid not in teams_map:
                                teams_map[cid] = {
                                    "names": [n for n in names if n],
                                    "league_id": None,
                                    "season": None,
                                    "fd_league": code,
                                }
                except Exception as exc:
                    logger.warning("football-data takım listesi çekilemedi (%s): %s", code, exc)

        if teams_map:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(teams_map, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("API takım havuzu güncellendi: %d takım", len(teams_map))
        return teams_map


class TeamMatcher:
    def __init__(
        self,
        aliases_path: Path = Path("team_aliases.json"),
        learned_path: Path = Path("cache/learned_team_mappings.json"),
        pending_path: Path = Path("public/kontrol_bekleyenler.json"),
        api_cache_path: Path = Path("cache/api_teams_cache.json"),
        fuzzy_threshold: float = 0.80,
    ) -> None:
        self.aliases_path = aliases_path
        self.learned_path = learned_path
        self.pending_path = pending_path
        self.fuzzy_threshold = fuzzy_threshold
        self.alias_to_canonical: dict[str, str] = {}
        self.team_meta: dict[str, dict[str, Any]] = {}
        self.learned_mappings: dict[str, str] = {}
        self._load_sources(api_cache_path)

    def _load_sources(self, api_cache_path: Path) -> None:
        if self.aliases_path.exists():
            data = json.loads(self.aliases_path.read_text(encoding="utf-8"))
            for cid, aliases in data.items():
                self.alias_to_canonical[normalize_team_name(cid)] = cid
                for alias in aliases:
                    self.alias_to_canonical[normalize_team_name(alias)] = cid

        api_teams = ApiTeamDirectory(cache_path=api_cache_path).load_teams()
        self.team_meta = api_teams
        for cid, meta in api_teams.items():
            for name in meta.get("names", []):
                norm = normalize_team_name(name)
                if norm and norm not in self.alias_to_canonical:
                    self.alias_to_canonical[norm] = cid

        if self.learned_path.exists():
            try:
                self.learned_mappings = json.loads(self.learned_path.read_text(encoding="utf-8"))
                for norm_name, cid in self.learned_mappings.items():
                    self.alias_to_canonical[norm_name] = cid
            except Exception:
                self.learned_mappings = {}

    def get_team_meta(self, canonical_id: str) -> dict[str, Any]:
        return self.team_meta.get(canonical_id, {})

    def _save_learned(self) -> None:
        if self.learned_mappings:
            self.learned_path.parent.mkdir(parents=True, exist_ok=True)
            self.learned_path.write_text(
                json.dumps(self.learned_mappings, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def resolve(self, raw_name: str) -> Optional[str]:
        norm = normalize_team_name(raw_name)
        if not norm:
            return None
        if norm in self.alias_to_canonical:
            return self.alias_to_canonical[norm]

        best_score = 0.0
        best_canonical: Optional[str] = None
        for known_norm, canonical_id in self.alias_to_canonical.items():
            score = SequenceMatcher(None, norm, known_norm).ratio()
            if score > best_score:
                best_score = score
                best_canonical = canonical_id

        if best_score >= self.fuzzy_threshold and best_canonical is not None:
            logger.info("Kalıcı fuzzy eşleşme: '%s' -> '%s' (%.2f)", raw_name, best_canonical, best_score)
            self.learned_mappings[norm] = best_canonical
            self.alias_to_canonical[norm] = best_canonical
            return best_canonical
        return None

    def partition_fixtures(
        self, fixtures: list[FixtureRecord]
    ) -> tuple[list[FixtureRecord], list[FixtureRecord], list[dict[str, str]]]:
        """
        (analiz_edilebilir_maclar, eslesemeyen_maclar, kontrol_bekleyen_kayitlar) döndürür.
        Eşleşemeyenler için sahte ID veya yüzde üretilmez.
        """
        matched: list[FixtureRecord] = []
        unmatched_fixtures: list[FixtureRecord] = []
        pending_records: list[dict[str, str]] = []

        for fx in fixtures:
            h_id = self.resolve(fx.home_team_raw)
            a_id = self.resolve(fx.away_team_raw)
            if h_id and a_id:
                fx.home_canonical_id = h_id
                fx.away_canonical_id = a_id
                matched.append(fx)
            else:
                unmatched_fixtures.append(fx)
                pending_records.append({
                    "source_match_id": fx.source_match_id,
                    "league_name": fx.league_name,
                    "home_team_raw": fx.home_team_raw,
                    "home_resolved": h_id or "UNMATCHED",
                    "away_team_raw": fx.away_team_raw,
                    "away_resolved": a_id or "UNMATCHED",
                })

        self._save_learned()
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        self.pending_path.write_text(
            json.dumps(pending_records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return matched, unmatched_fixtures, pending_records
