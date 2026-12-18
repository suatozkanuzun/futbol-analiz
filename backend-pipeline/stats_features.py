"""
Aşama 3: İstatistik Toplama ve Özellik Üretimi (Feature Engineering)
- football-data.org (10 istek/dk, 12 lig) ve API-Football (100 istek/gün) için
  agresif disk önbelleği (TTL tabanlı), rate-limit koruması ve detaylı hata loglama.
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
    match_importance_home: float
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
        self.fd_key = os.getenv("FOOTBALL_DATA_ORG_KEY", "").strip()
        self.af_key = os.getenv("API_FOOTBALL_KEY", "").strip()
        self.daily_budget = daily_api_football_budget
        self.af_calls_today = 0
        self.af_standings_ok = 0
        self.af_errors_sample: list[str] = []
        self.af_rate_limited = False
        self.af_blocked_seasons: set[int] = set()
        self._last_fd_call_ts = 0.0

    def _record_af_error(self, msg: str) -> None:
        if len(self.af_errors_sample) < 5 and msg not in self.af_errors_sample:
            self.af_errors_sample.append(msg)
        logger.warning("API-Football uyarısı: %s", msg)

    def fetch_standings(self, league_code: str, ttl_seconds: int = 21600) -> list[dict[str, Any]]:
        cache_key = f"standings_{league_code}"
        cached = self.cache.get(cache_key, ttl_seconds)
        if cached is not None:
            return cached
        if self.fd_key:
            url = f"https://api.football-data.org/v4/competitions/{league_code}/standings"
            for attempt in range(2):
                elapsed = time.time() - self._last_fd_call_ts
                if elapsed < 6.2:
                    time.sleep(6.2 - elapsed)
                try:
                    self._last_fd_call_ts = time.time()
                    resp = requests.get(url, headers={"X-Auth-Token": self.fd_key}, timeout=15)
                    if resp.status_code == 200:
                        standings = resp.json().get("standings", [])
                        table = standings[0].get("table", []) if standings else []
                        self.cache.set(cache_key, table)
                        return table
                    if resp.status_code == 429 and attempt == 0:
                        logger.info("football-data 429 (%s); 12 sn beklenip tekrar deneniyor...", league_code)
                        time.sleep(12)
                        continue
                    logger.warning("football-data standings HTTP %s (%s)", resp.status_code, league_code)
                    return []
                except Exception as exc:
                    logger.warning("football-data standings hatası (%s): %s", league_code, exc)
                    return []
        return []

    def fetch_fd_standings_map(
        self, league_code: str, ttl_seconds: int = 21600
    ) -> dict[str, dict[str, Any]]:
        """football-data.org puan durumunu TeamMatcher uyumlu dict formatında döndürür."""
        table = self.fetch_standings(league_code, ttl_seconds=ttl_seconds)
        result: dict[str, dict[str, Any]] = {}
        tr_map = {"W": "G", "D": "B", "L": "M"}
        for row in table:
            t = row.get("team", {})
            tid = t.get("id")
            if not tid:
                continue
            played = max(1, int(row.get("playedGames", 1) or 1))
            gf = float(row.get("goalsFor", 0) or 0)
            ga = float(row.get("goalsAgainst", 0) or 0)
            raw_form = str(row.get("form") or "").replace(",", "")[-5:]
            form_tr = "-".join(tr_map.get(ch, ch) for ch in raw_form) if raw_form else "-"
            pts_sum = sum(3 if ch == "W" else 1 if ch == "D" else 0 for ch in raw_form)
            form_ppm = round(pts_sum / len(raw_form), 2) if raw_form else round(float(row.get("points", 0) or 0) / played, 2)
            result[f"fd_{tid}"] = {
                "rank": row.get("position"),
                "points": row.get("points"),
                "played": played,
                "form_last_5": form_tr,
                "form_ppm": form_ppm,
                "gf_per_match": round(gf / played, 2),
                "ga_per_match": round(ga / played, 2),
            }
        return result

    def fetch_fd_team_recent_stats(
        self, fd_team_id: int, limit: int = 10, ttl_seconds: int = 43200
    ) -> dict[str, Any]:
        """football-data.org üzerinden takımın son N bitmiş resmi maçını çeker (zaman ağırlıklı gol/form)."""
        cache_key = f"fd_recent_{fd_team_id}_{limit}"
        cached = self.cache.get(cache_key, ttl_seconds)
        if cached is not None:
            return cached
        if not self.fd_key:
            return {}

        url = f"https://api.football-data.org/v4/teams/{fd_team_id}/matches"
        raw_matches: list[dict[str, Any]] = []
        for attempt in range(2):
            elapsed = time.time() - self._last_fd_call_ts
            if elapsed < 6.2:
                time.sleep(6.2 - elapsed)
            try:
                self._last_fd_call_ts = time.time()
                resp = requests.get(
                    url,
                    headers={"X-Auth-Token": self.fd_key},
                    params={"status": "FINISHED", "limit": limit},
                    timeout=15,
                )
                if resp.status_code == 200:
                    raw_matches = resp.json().get("matches", []) or []
                    break
                if resp.status_code == 429 and attempt == 0:
                    logger.info("football-data 429 (team %s); 12 sn beklenip tekrar deneniyor...", fd_team_id)
                    time.sleep(12)
                    continue
                logger.warning("football-data recent HTTP %s (team=%s)", resp.status_code, fd_team_id)
                return {}
            except Exception as exc:
                logger.warning("football-data recent hatası (team=%s): %s", fd_team_id, exc)
                return {}

        if not raw_matches:
            return {}

        # Tarihe göre eskiden yeniye sırala (yakın maçlara daha yüksek ağırlık)
        raw_matches.sort(key=lambda m: str(m.get("utcDate", "")))
        w_sum = 0.0
        w_gf = w_ga = 0.0
        h_gf_sum = h_ga_sum = h_cnt = 0.0
        a_gf_sum = a_ga_sum = a_cnt = 0.0
        form_chars: list[str] = []
        pts_total = 0
        recent_summary: list[str] = []
        h2h_records: list[dict[str, Any]] = []

        for idx, m in enumerate(raw_matches):
            ft = m.get("score", {}).get("fullTime", {})
            hg, ag = ft.get("home"), ft.get("away")
            if hg is None or ag is None:
                continue
            hg, ag = int(hg), int(ag)
            home_id = m.get("homeTeam", {}).get("id")
            away_id = m.get("awayTeam", {}).get("id")
            is_home = (home_id == fd_team_id)
            gf = hg if is_home else ag
            ga = ag if is_home else hg
            opp_id = away_id if is_home else home_id

            # Lineer zaman ağırlığı (en eski ~0.6, en yeni ~1.4)
            w = 0.6 + 0.8 * ((idx + 1) / max(1, len(raw_matches)))
            w_sum += w
            w_gf += w * gf
            w_ga += w * ga
            if is_home:
                h_gf_sum += gf
                h_ga_sum += ga
                h_cnt += 1
            else:
                a_gf_sum += gf
                a_ga_sum += ga
                a_cnt += 1

            if gf > ga:
                res_char = "G"
                pts_total += 3
            elif gf == ga:
                res_char = "B"
                pts_total += 1
            else:
                res_char = "M"
            form_chars.append(res_char)
            recent_summary.append(f"{gf}-{ga} ({res_char})")
            if opp_id is not None:
                h2h_records.append({"opp_id": int(opp_id), "gf": gf, "ga": ga})

        if w_sum <= 0:
            return {}

        n = len(form_chars)
        avg_gf = round(w_gf / w_sum, 2)
        avg_ga = round(w_ga / w_sum, 2)
        stats = {
            "played_recent": n,
            "gf_per_match": avg_gf,
            "ga_per_match": avg_ga,
            "home_gf_per_match": round(h_gf_sum / h_cnt, 2) if h_cnt > 0 else avg_gf,
            "home_ga_per_match": round(h_ga_sum / h_cnt, 2) if h_cnt > 0 else avg_ga,
            "away_gf_per_match": round(a_gf_sum / a_cnt, 2) if a_cnt > 0 else avg_gf,
            "away_ga_per_match": round(a_ga_sum / a_cnt, 2) if a_cnt > 0 else avg_ga,
            "form_last_5": "-".join(form_chars[-5:]),
            "form_ppm": round(pts_total / max(1, n), 2),
            "recent_results": recent_summary[-5:],
            "h2h_records": h2h_records,
        }
        self.cache.set(cache_key, stats)
        return stats

    def fetch_af_standings(
        self, league_id: int, season: int, ttl_seconds: int = 43200
    ) -> dict[str, dict[str, Any]]:
        """API-Football üzerinden bir ligin tüm puan durumu ve form verisini tek istekte 12 saat cache ile çeker."""
        cache_key = f"af_standings_{league_id}_{season}"
        cached = self.cache.get(cache_key, ttl_seconds)
        if cached is not None:
            return cached

        result: dict[str, dict[str, Any]] = {}
        if not self.af_key:
            self._record_af_error("API_FOOTBALL_KEY boş.")
            return result
        if season in self.af_blocked_seasons or self.af_rate_limited or self.af_calls_today >= self.daily_budget:
            return result

        try:
            self.af_calls_today += 1
            resp = requests.get(
                "https://v3.football.api-sports.io/standings",
                headers={"x-apisports-key": self.af_key},
                params={"league": league_id, "season": season},
                timeout=15,
            )
            if resp.status_code != 200:
                self._record_af_error(f"HTTP {resp.status_code} (league={league_id}, season={season})")
                return result

            body = resp.json()
            errors = body.get("errors")
            if errors:
                err_str = json.dumps(errors, ensure_ascii=False)
                self._record_af_error(f"league={league_id} season={season} errors={err_str}")
                err_low = err_str.lower()
                if "do not have access to this season" in err_low:
                    self.af_blocked_seasons.add(season)
                    logger.warning("API-Football sezon=%s ücretsiz planda kapalı; kalan istekler durduruldu.", season)
                if "ratelimit" in err_low or "rate limit" in err_low or "request limit" in err_low:
                    self.af_rate_limited = True
                return result

            resp_list = body.get("response", [])
            if resp_list:
                standings_groups = resp_list[0].get("league", {}).get("standings", [])
                for group in standings_groups:
                    for row in group:
                        t = row.get("team", {})
                        tid = t.get("id")
                        if not tid:
                            continue
                        played = max(1, int(row.get("all", {}).get("played", 1) or 1))
                        goals = row.get("all", {}).get("goals", {})
                        gf = float(goals.get("for", 0) or 0)
                        ga = float(goals.get("against", 0) or 0)
                        raw_form = str(row.get("form") or "")[-5:]
                        tr_map = {"W": "G", "D": "B", "L": "M"}
                        form_tr = "-".join(tr_map.get(ch, ch) for ch in raw_form) if raw_form else "-"
                        pts_sum = sum(3 if ch == "W" else 1 if ch == "D" else 0 for ch in raw_form)
                        form_ppm = round(pts_sum / len(raw_form), 2) if raw_form else round(float(row.get("points", 0) or 0) / played, 2)
                        home_block = row.get("home", {}) or {}
                        away_block = row.get("away", {}) or {}
                        h_played = max(1, int(home_block.get("played", 0) or 1))
                        a_played = max(1, int(away_block.get("played", 0) or 1))
                        h_goals = home_block.get("goals", {}) or {}
                        a_goals = away_block.get("goals", {}) or {}
                        result[f"af_{tid}"] = {
                            "rank": row.get("rank"),
                            "points": row.get("points"),
                            "played": played,
                            "form_last_5": form_tr,
                            "form_ppm": form_ppm,
                            "gf_per_match": round(gf / played, 2),
                            "ga_per_match": round(ga / played, 2),
                            "home_gf_per_match": round(float(h_goals.get("for", gf) or 0) / h_played, 2) if home_block.get("played") else round(gf / played, 2),
                            "home_ga_per_match": round(float(h_goals.get("against", ga) or 0) / h_played, 2) if home_block.get("played") else round(ga / played, 2),
                            "away_gf_per_match": round(float(a_goals.get("for", gf) or 0) / a_played, 2) if away_block.get("played") else round(gf / played, 2),
                            "away_ga_per_match": round(float(a_goals.get("against", ga) or 0) / a_played, 2) if away_block.get("played") else round(ga / played, 2),
                        }
            if result:
                self.af_standings_ok += 1
                self.cache.set(cache_key, result)
            else:
                logger.info("API-Football boş standings döndü (league=%s, season=%s)", league_id, season)
        except Exception as exc:
            self._record_af_error(f"istisna league={league_id} season={season}: {exc}")
        return result

    def fetch_team_recent_matches(
        self, team_id: str, limit: int = 10, ttl_seconds: int = 43200
    ) -> list[dict[str, Any]]:
        cache_key = f"recent_{team_id}_{limit}"
        cached = self.cache.get(cache_key, ttl_seconds)
        if cached is not None:
            return cached
        if self.af_key and not self.af_rate_limited and self.af_calls_today < self.daily_budget:
            try:
                self.af_calls_today += 1
                resp = requests.get(
                    "https://v3.football.api-sports.io/fixtures",
                    headers={"x-apisports-key": self.af_key},
                    params={"team": team_id, "last": limit, "status": "FT"},
                    timeout=15,
                )
                if resp.status_code == 200:
                    body = resp.json()
                    if body.get("errors"):
                        self._record_af_error(f"recent team={team_id} errors={json.dumps(body['errors'], ensure_ascii=False)}")
                        return []
                    matches = body.get("response", [])
                    self.cache.set(cache_key, matches)
                    return matches
            except Exception as exc:
                self._record_af_error(f"recent hatası team={team_id}: {exc}")
        return []
