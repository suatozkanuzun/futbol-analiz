"""
Aşama 5: Sakatlık, Ceza ve Spor Haber RSS Katmanı
- API-Football /injuries endpoint'i + standart XML RSS tarayıcısı.
- Pozisyon kritikliğine göre (Kaleci, Stoper, Ana Golcü) SADECE Dixon-Coles lambda
  ayar katsayısı (home_adj / away_adj) ve veri tamlığı etiketi üretir; doğrudan oran üretmez.
"""
from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# Pozisyon kritikliğine göre gol beklentisi etki katsayıları
POSITION_ATTACK_PENALTY = {
    "FW": 0.92,  # Ana golcü eksikliği: takımın gol beklentisi %8 düşer
    "MF": 0.96,
    "DF": 0.98,
    "GK": 0.99,
}
POSITION_DEFENSE_PENALTY_FOR_OPPONENT = {
    "GK": 1.07,  # Kaleci eksikliği: rakibin gol beklentisi %7 artar
    "DF": 1.05,  # Stoper/savunma eksikliği: rakibin gol beklentisi %5 artar
    "MF": 1.02,
    "FW": 1.00,
}

RSS_FEEDS = [
    "https://www.trtspor.com.tr/sondakika.rss",
    "https://www.ntvspor.net/rss/anasayfa",
]

INJURY_KEYWORDS = ("sakat", "cezalı", "kadro dışı", "forma giyemeyecek", "ameliyat", "kart cezalısı")


@dataclass
class AdjustmentResult:
    home_lambda_adj: float
    away_lambda_adj: float
    data_completeness: str  # "injury_verified" | "stats_only"
    notes_tr: list[str]


class InjuryAndNewsAnalyzer:
    """Sakatlık/ceza API'si ve spor RSS başlıklarından maç ayar katsayısı hesaplar."""

    def __init__(self, af_api_key: Optional[str] = None) -> None:
        self.af_api_key = af_api_key or os.getenv("API_FOOTBALL_KEY", "")

    def fetch_rss_headlines(self, timeout: int = 8) -> list[str]:
        headlines: list[str] = []
        for url in RSS_FEEDS:
            try:
                resp = requests.get(url, timeout=timeout, headers={"User-Agent": "FutbolAnalizBot/1.0"})
                if resp.status_code != 200:
                    continue
                root = ET.fromstring(resp.content)
                for item in root.findall(".//item/title"):
                    if item.text:
                        headlines.append(item.text.strip())
            except Exception as exc:
                logger.debug("RSS okunamadı (%s): %s", url, exc)
        return headlines

    def fetch_api_injuries(self, fixture_id: str) -> list[dict[str, str]]:
        if not self.af_api_key or not fixture_id.isdigit():
            return []
        try:
            resp = requests.get(
                "https://v3.football.api-sports.io/injuries",
                headers={"x-apisports-key": self.af_api_key},
                params={"fixture": fixture_id},
                timeout=10,
            )
            if resp.status_code != 200:
                return []
            out = []
            for row in resp.json().get("response", []):
                player = row.get("player", {})
                team = row.get("team", {})
                out.append({
                    "team_name": str(team.get("name", "")),
                    "player_name": str(player.get("name", "")),
                    "position": str(player.get("type", "MF"))[:2].upper(),
                    "reason": str(player.get("reason", "Sakatlık")),
                })
            return out
        except Exception as exc:
            logger.debug("Sakatlık endpoint hatası: %s", exc)
            return []

    def compute_adjustments(
        self,
        home_team_name: str,
        away_team_name: str,
        injuries_home: list[dict[str, str]],
        injuries_away: list[dict[str, str]],
        rss_headlines: Optional[list[str]] = None,
        api_verified: bool = False,
    ) -> AdjustmentResult:
        h_adj = 1.0
        a_adj = 1.0
        notes: list[str] = []

        for inj in injuries_home[:4]:
            pos = inj.get("position", "MF")
            h_adj *= POSITION_ATTACK_PENALTY.get(pos, 0.98)
            a_adj *= POSITION_DEFENSE_PENALTY_FOR_OPPONENT.get(pos, 1.0)
            notes.append(f"{home_team_name}: {inj.get('player_name')} ({pos}) eksik")

        for inj in injuries_away[:4]:
            pos = inj.get("position", "MF")
            a_adj *= POSITION_ATTACK_PENALTY.get(pos, 0.98)
            h_adj *= POSITION_DEFENSE_PENALTY_FOR_OPPONENT.get(pos, 1.0)
            notes.append(f"{away_team_name}: {inj.get('player_name')} ({pos}) eksik")

        # Haber RSS taraması: sadece haber başlığına göre hafif ayar katsayısı
        for title in (rss_headlines or []):
            low = title.lower()
            if any(k in low for k in INJURY_KEYWORDS):
                if home_team_name.lower() in low:
                    h_adj *= 0.98
                    notes.append(f"Haber sinyali ({home_team_name}): {title[:60]}")
                elif away_team_name.lower() in low:
                    a_adj *= 0.98
                    notes.append(f"Haber sinyali ({away_team_name}): {title[:60]}")

        completeness = "injury_verified" if (api_verified or injuries_home or injuries_away) else "stats_only"
        return AdjustmentResult(
            home_lambda_adj=round(max(0.75, min(1.25, h_adj)), 3),
            away_lambda_adj=round(max(0.75, min(1.25, a_adj)), 3),
            data_completeness=completeness,
            notes_tr=notes,
        )
