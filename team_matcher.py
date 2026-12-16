"""
Takım Adı Eşleştirme Katmanı (Sahte ID Yok):
1) İstatistik API'sinden (football-data.org / API-Football) seçili liglerin takım listesini çeker
   ve 24 saatlik cache'te tutar.
2) Bülten takım adlarını normalize edip API takım havuzuyla ayarlanabilir eşikte fuzzy matching yapar.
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
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import requests

from providers_base import FixtureRecord

logger = logging.getLogger(__name__)

TR_CHAR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
STOP_WORDS = {"fk", "sk", "fc", "cf", "ac", "as", "sc", "afc", "bk", "jk", "spor", "kulubu"}
DEFAULT_FD_LEAGUES = ["PL", "PD", "BL1", "SA", "FL1", "CL"]


def normalize_team_name(name: str) -> str:
    cleaned = name.translate(TR_CHAR_MAP).lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t not in STOP_WORDS]
    return " ".join(tokens) if tokens else cleaned


class ApiTeamDirectory:
    """Seçili liglerin takım listelerini istatistik API'sinden çekip 24 saat cache'ler."""

    def __init__(self, cache_path: Path = Path("cache/api_teams_cache.json"), ttl_seconds: int = 86400) -> None:
        self.cache_path = cache_path
        self.ttl_seconds = ttl_seconds
        self.fd_key = os.getenv("FOOTBALL_DATA_ORG_KEY", "").strip()

    def load_teams(self) -> dict[str, list[str]]:
        if self.cache_path.exists() and (time.time() - self.cache_path.stat().st_mtime) < self.ttl_seconds:
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        teams_map: dict[str, list[str]] = {}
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
                            teams_map[cid] = [n for n in names if n]
                except Exception as exc:
                    logger.warning("Takım listesi çekilemedi (%s): %s", code, exc)

        if teams_map:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(teams_map, ensure_ascii=False, indent=2), encoding="utf-8")
        return teams_map


class TeamMatcher:
    def __init__(
        self,
        aliases_path: Path = Path("team_aliases.json"),
        learned_path: Path = Path("cache/learned_team_mappings.json"),
        pending_path: Path = Path("public/kontrol_bekleyenler.json"),
        api_cache_path: Path = Path("cache/api_teams_cache.json"),
        fuzzy_threshold: float = 0.84,
    ) -> None:
        self.aliases_path = aliases_path
        self.learned_path = learned_path
        self.pending_path = pending_path
        self.fuzzy_threshold = fuzzy_threshold
        self.alias_to_canonical: dict[str, str] = {}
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
        for cid, names in api_teams.items():
            for name in names:
                norm = normalize_team_name(name)
                if norm not in self.alias_to_canonical:
                    self.alias_to_canonical[norm] = cid

        if self.learned_path.exists():
            try:
                self.learned_mappings = json.loads(self.learned_path.read_text(encoding="utf-8"))
                for norm_name, cid in self.learned_mappings.items():
                    self.alias_to_canonical[norm_name] = cid
            except Exception:
                self.learned_mappings = {}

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
