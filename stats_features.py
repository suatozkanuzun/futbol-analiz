"""
Aşama 3: İstatistik Toplama ve Özellik Üretimi (Feature Engineering)
- football-data.org (10 istek/dk, 12 lig) ve API-Football (100 istek/gün) için
  agresif disk önbelleği (TTL tabanlı) ve günlük istek bütçesi yönetimi.
- Girdiler: Son 10 maç formu, iç saha/deplasman ayrımı, H2H, puan durumu/farkı,
  maçın önemi (şampiyonluk, Avrupa, düşme hattı, hafta kritikliği).
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)


@dataclass
class MatchFeatures:
    home_team_id: str
    away_team_id: str
    home_last10_gf: float
    home_last10_ga: float
    away_last10_gf: float
    away_last10_ga: float
    home_home_gf: float
    home_home_ga: float
    away_away_gf: float
    away_away_ga: float
    home_form_pts_per_match: float
    away_form_pts_per_match: float
    h2h_home_win_rate: float
    h2h_avg_total_goals: float
    home_rank: int
    away_rank: int
    points_diff: int
    match_importance_home: float  # 1.0 normal, >1.0 kritik (şampiyonluk/düşme/Avrupa)
    match_importance_away: float


class AggressiveDiskCache:
    """API kotalarını korumak için JSON tabanlı TTL disk önbelleği."""

    def __init__(self, cache_dir: Path = Path("cache/stats")) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, ttl_seconds: int) -> Optional[Any]:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        if (time.time() - path.stat().st_mtime) > ttl_seconds:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def set(self, key: str, value: Any) -> None:
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class StatsCollector:
    """football-data.org + API-Football hibrit istatistik toplayıcı (günlük bütçe korumalı)."""

    def __init__(
        self,
        cache: Optional[AggressiveDiskCache] = None,
        daily_api_football_budget: int = 85,
    ) -> None:
        self.cache = cache or AggressiveDiskCache()
        self.fd_key = os.getenv("FOOTBALL_DATA_ORG_KEY", "")
        self.af_key = os.getenv("API_FOOTBALL_KEY", "")
        self.daily_budget = daily_api_football_budget
        self.af_calls_today = 0

    def fetch_standings(self, league_code: str, ttl_seconds: int = 21600) -> list[dict[str, Any]]:
        """Puan durumunu 6 saatlik cache ile çeker."""
        cache_key = f"standings_{league_code}"
        cached = self.cache.get(cache_key, ttl_seconds)
        if cached is not None:
            return cached

        if self.fd_key:
            try:
                url = f"https://api.football-data.org/v4/competitions/{league_code}/standings"
                resp = requests.get(url, headers={"X-Auth-Token": self.fd_key}, timeout=15)
                if resp.status_code == 200:
                    table = resp.json().get("standings", [{}])[0].get("table", [])
                    self.cache.set(cache_key, table)
                    return table
            except Exception as exc:
                logger.warning("football-data standings hatası (%s): %s", league_code, exc)

        return []

    def fetch_team_recent_matches(
        self, team_id: str, limit: int = 10, ttl_seconds: int = 43200
    ) -> list[dict[str, Any]]:
        """Takımın son 10 maçını 12 saatlik cache ile çeker."""
        cache_key = f"recent_{team_id}_{limit}"
        cached = self.cache.get(cache_key, ttl_seconds)
        if cached is not None:
            return cached

        if self.af_key and self.af_calls_today < self.daily_budget:
            try:
                self.af_calls_today += 1
                resp = requests.get(
                    "https://v3.football.api-sports.io/fixtures",
                    headers={"x-apisports-key": self.af_key},
                    params={"team": team_id, "last": limit, "status": "FT"},
                    timeout=15,
                )
                if resp.status_code == 200:
                    matches = resp.json().get("response", [])
                    self.cache.set(cache_key, matches)
                    return matches
            except Exception as exc:
                logger.warning("API-Football son maçlar hatası (%s): %s", team_id, exc)

        return []


class FeatureBuilder:
    """Ham maç geçmişi ve puan durumundan model özellik vektörü üretir."""

    @staticmethod
    def compute_importance(rank: int, total_teams: int, week: int, total_weeks: int) -> float:
        """
        Maçın önemi katsayısı (1.00 - 1.25):
        - Sezonun son %30'luk diliminde şampiyonluk (ilk 3), Avrupa (4-5) ve düşme hattı (son 4)
          maçlarına ek ağırlık verir.
        """
        season_progress = week / max(total_weeks, 1)
        if season_progress < 0.65:
            return 1.0
        late_boost = 0.15 * ((season_progress - 0.65) / 0.35)
        if rank <= 3 or rank >= max(total_teams - 3, 1):
            return round(1.0 + late_boost + 0.10, 3)
        if rank <= 6:
            return round(1.0 + late_boost * 0.6, 3)
        return 1.0

    @staticmethod
    def _summarize_matches(
        matches: list[dict[str, Any]], team_id: str, venue_filter: Optional[str] = None
    ) -> tuple[float, float, float]:
        """(atılan_gol_ort, yenilen_gol_ort, maç_başı_puan) döndürür."""
        gf_list: list[int] = []
        ga_list: list[int] = []
        pts_list: list[int] = []

        for m in matches:
            is_home = m.get("home_team_id") == team_id
            if venue_filter == "HOME" and not is_home:
                continue
            if venue_filter == "AWAY" and is_home:
                continue
            hg = int(m.get("home_goals", 0))
            ag = int(m.get("away_goals", 0))
            gf, ga = (hg, ag) if is_home else (ag, hg)
            gf_list.append(gf)
            ga_list.append(ga)
            pts_list.append(3 if gf > ga else (1 if gf == ga else 0))

        if not gf_list:
            return 1.25, 1.25, 1.35
        n = len(gf_list)
        return round(sum(gf_list) / n, 3), round(sum(ga_list) / n, 3), round(sum(pts_list) / n, 3)

    def build(
        self,
        home_id: str,
        away_id: str,
        home_history: list[dict[str, Any]],
        away_history: list[dict[str, Any]],
        h2h_matches: list[dict[str, Any]],
        home_standing: dict[str, int],
        away_standing: dict[str, int],
        week: int = 20,
        total_weeks: int = 38,
        total_teams: int = 20,
    ) -> MatchFeatures:
        h_gf10, h_ga10, h_ppm = self._summarize_matches(home_history[-10:], home_id)
        a_gf10, a_ga10, a_ppm = self._summarize_matches(away_history[-10:], away_id)
        h_hgf, h_hga, _ = self._summarize_matches(home_history[-10:], home_id, "HOME")
        a_agf, a_aga, _ = self._summarize_matches(away_history[-10:], away_id, "AWAY")

        if h2h_matches:
            h2h_hw = sum(
                1 for m in h2h_matches
                if (m["home_team_id"] == home_id and m["home_goals"] > m["away_goals"])
                or (m["away_team_id"] == home_id and m["away_goals"] > m["home_goals"])
            ) / len(h2h_matches)
            h2h_goals = sum(m["home_goals"] + m["away_goals"] for m in h2h_matches) / len(h2h_matches)
        else:
            h2h_hw, h2h_goals = 0.45, 2.5

        h_rank = int(home_standing.get("rank", 10))
        a_rank = int(away_standing.get("rank", 10))
        pts_diff = int(home_standing.get("points", 0)) - int(away_standing.get("points", 0))

        return MatchFeatures(
            home_team_id=home_id,
            away_team_id=away_id,
            home_last10_gf=h_gf10,
            home_last10_ga=h_ga10,
            away_last10_gf=a_gf10,
            away_last10_ga=a_ga10,
            home_home_gf=h_hgf,
            home_home_ga=h_hga,
            away_away_gf=a_agf,
            away_away_ga=a_aga,
            home_form_pts_per_match=h_ppm,
            away_form_pts_per_match=a_ppm,
            h2h_home_win_rate=round(h2h_hw, 3),
            h2h_avg_total_goals=round(h2h_goals, 3),
            home_rank=h_rank,
            away_rank=a_rank,
            points_diff=pts_diff,
            match_importance_home=self.compute_importance(h_rank, total_teams, week, total_weeks),
            match_importance_away=self.compute_importance(a_rank, total_teams, week, total_weeks),
        )
