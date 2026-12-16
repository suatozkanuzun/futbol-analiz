"""
Takım Adı Eşleştirme Katmanı:
1) canonical_id sözlüğü (tam eşleşme)
2) Türkçe karakter & kulüp eki normalizasyonu + fuzzy matching
3) Eşleşemeyen takımları "kontrol bekleyenler" (pending_team_matches.json) listesine yazar;
   eşleşemeyen maçlar için kesinlikle tahmin üretilmez.
"""
from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

from providers_base import FixtureRecord

logger = logging.getLogger(__name__)

TR_CHAR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
STOP_WORDS = {"fk", "sk", "fc", "cf", "ac", "as", "sc", "afc", "bk", "jk", "spor", "kulubu"}


def normalize_team_name(name: str) -> str:
    cleaned = name.translate(TR_CHAR_MAP).lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t not in STOP_WORDS]
    return " ".join(tokens) if tokens else cleaned


class TeamMatcher:
    def __init__(
        self,
        aliases_path: Path = Path("config/team_aliases.json"),
        pending_path: Path = Path("cache/pending_team_matches.json"),
        fuzzy_threshold: float = 0.84,
    ) -> None:
        self.aliases_path = aliases_path
        self.pending_path = pending_path
        self.fuzzy_threshold = fuzzy_threshold
        self.alias_to_canonical: dict[str, str] = {}
        self._load_aliases()

    def _load_aliases(self) -> None:
        if not self.aliases_path.exists():
            logger.warning("Takım sözlüğü bulunamadı: %s", self.aliases_path)
            return
        data = json.loads(self.aliases_path.read_text(encoding="utf-8"))
        for canonical_id, aliases in data.items():
            self.alias_to_canonical[normalize_team_name(canonical_id)] = canonical_id
            for alias in aliases:
                self.alias_to_canonical[normalize_team_name(alias)] = canonical_id

    def resolve(self, raw_name: str) -> Optional[str]:
        norm = normalize_team_name(raw_name)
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
            logger.info("Fuzzy eşleşme: '%s' -> '%s' (%.2f)", raw_name, best_canonical, best_score)
            return best_canonical
        return None

    def filter_and_match(
        self, fixtures: list[FixtureRecord]
    ) -> tuple[list[FixtureRecord], list[dict[str, str]]]:
        matched: list[FixtureRecord] = []
        pending: list[dict[str, str]] = []

        for fx in fixtures:
            h_id = self.resolve(fx.home_team_raw)
            a_id = self.resolve(fx.away_team_raw)
            if h_id and a_id:
                fx.home_canonical_id = h_id
                fx.away_canonical_id = a_id
                matched.append(fx)
            else:
                pending.append(
                    {
                        "source_match_id": fx.source_match_id,
                        "league_name": fx.league_name,
                        "home_team_raw": fx.home_team_raw,
                        "home_resolved": h_id or "UNMATCHED",
                        "away_team_raw": fx.away_team_raw,
                        "away_resolved": a_id or "UNMATCHED",
                    }
                )

        if pending:
            self.pending_path.parent.mkdir(parents=True, exist_ok=True)
            self.pending_path.write_text(
                json.dumps(pending, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            logger.warning(
                "%d maç takım eşleşemediği için kontrol bekleyenlere alındı.", len(pending)
            )
        return matched, pending
