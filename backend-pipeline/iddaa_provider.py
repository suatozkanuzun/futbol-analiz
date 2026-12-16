"""
Birincil Veri Kaynağı: iddaa.com/program/futbol bülteni adaptörü.
1) Önce yapılandırılmış XHR/JSON endpoint'ini makul bekleme ve cache ile dener.
2) Yanıt alınamazsa veya yapı değişirse Playwright ile ağ isteklerini (XHR/Fetch) dinler.
3) Marka/bahis unsurlarını temizleyerek yalnızca maç/takım/istatistik verisi döndürür.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests

from providers_base import FixtureProvider, FixtureRecord, OddsProvider, OddsRecord, ProviderError

logger = logging.getLogger(__name__)


class IddaaBulletinProvider(FixtureProvider, OddsProvider):
    """iddaa.com futbol programından XHR + Playwright fallback ile veri okur."""

    PROGRAM_URL = "https://www.iddaa.com/program/futbol"
    # Bilinen XHR aday endpoint'leri (ortam değişkeniyle ezilebilir)
    DEFAULT_XHR_ENDPOINTS = [
        os.getenv("IDDAA_XHR_URL", "").strip(),
        "https://sportsbookv2.iddaa.com/sportsbook/events?st=1&type=0&version=0",
        "https://api.iddaa.com.tr/SportsProgram/basic/1",
    ]

    def __init__(
        self,
        cache_dir: Path = Path("cache"),
        cache_ttl_seconds: int = 1800,
        request_delay_seconds: float = 2.0,
        use_playwright_fallback: bool = True,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "iddaa_bulletin_cache.json"
        self.cache_ttl_seconds = cache_ttl_seconds
        self.request_delay_seconds = request_delay_seconds
        self.use_playwright_fallback = use_playwright_fallback
        self._last_payload: Optional[dict[str, Any]] = None

    @property
    def name(self) -> str:
        return "iddaa_bulletin_primary"

    def _read_cache(self) -> Optional[dict[str, Any]]:
        if not self.cache_file.exists():
            return None
        age = time.time() - self.cache_file.stat().st_mtime
        if age > self.cache_ttl_seconds:
            return None
        try:
            return json.loads(self.cache_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Cache okunamadı (%s): %s", self.cache_file, exc)
            return None

    def _write_cache(self, payload: dict[str, Any]) -> None:
        try:
            self.cache_file.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("Cache yazılamadı: %s", exc)

    def _fetch_via_xhr(self) -> Optional[dict[str, Any]]:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "tr-TR,tr;q=0.9",
            "Referer": "https://www.iddaa.com/",
        }
        for url in self.DEFAULT_XHR_ENDPOINTS:
            if not url:
                continue
            try:
                time.sleep(self.request_delay_seconds)
                resp = requests.get(url, headers=headers, timeout=15)
                if resp.status_code == 200:
                    data = resp.json()
                    if self._looks_like_event_payload(data):
                        logger.info("XHR endpoint başarılı: %s", url)
                        return data if isinstance(data, dict) else {"events": data}
                else:
                    logger.info("XHR endpoint %s durum kodu: %s", url, resp.status_code)
            except Exception as exc:
                logger.warning("XHR denemesi başarısız (%s): %s", url, exc)
        return None

    def _fetch_via_playwright(self) -> Optional[dict[str, Any]]:
        """XHR adayları başarısız olursa Playwright ile ağ trafiğinden JSON yakalar."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            logger.warning("Playwright kurulu değil: %s", exc)
            return None

        captured: list[dict[str, Any]] = []
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(locale="tr-TR")
                page = context.new_page()

                def on_response(response: Any) -> None:
                    try:
                        if response.status == 200 and "json" in (
                            response.headers.get("content-type", "").lower()
                        ):
                            if any(k in response.url.lower() for k in ("event", "program", "sport")):
                                body = response.json()
                                if self._looks_like_event_payload(body):
                                    captured.append(
                                        body if isinstance(body, dict) else {"events": body}
                                    )
                    except Exception:
                        pass

                page.on("response", on_response)
                page.goto(self.PROGRAM_URL, wait_until="networkidle", timeout=30000)
                page.wait_for_timeout(3000)
                browser.close()
        except Exception as exc:
            logger.warning("Playwright yakalama hatası: %s", exc)
            return None

        return captured[0] if captured else None

    @staticmethod
    def _looks_like_event_payload(data: Any) -> bool:
        if isinstance(data, dict):
            data_str = json.dumps(data)[:2000].lower()
            return any(k in data_str for k in ("events", "home", "competitors", "hn", "an", "eid"))
        if isinstance(data, list) and len(data) > 0:
            return True
        return False

    def _get_raw_payload(self) -> dict[str, Any]:
        if self._last_payload is not None:
            return self._last_payload

        cached = self._read_cache()
        if cached is not None:
            logger.info("Birincil kaynak cache'ten okundu.")
            self._last_payload = cached
            return cached

        payload = self._fetch_via_xhr()
        if payload is None and self.use_playwright_fallback:
            logger.info("XHR başarısız, Playwright fallback başlatılıyor...")
            payload = self._fetch_via_playwright()

        if payload is None:
            raise ProviderError(
                "Birincil kaynak (iddaa.com) erişilemedi veya JSON yapısı değişti."
            )

        self._write_cache(payload)
        self._last_payload = payload
        return payload

    def _extract_events(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        if "data" in payload and isinstance(payload["data"], dict):
            if "events" in payload["data"]:
                return payload["data"]["events"]
        if "events" in payload and isinstance(payload["events"], list):
            return payload["events"]
        return []

    def fetch_fixtures(self) -> list[FixtureRecord]:
        payload = self._get_raw_payload()
        events = self._extract_events(payload)
        if not events:
            raise ProviderError("Birincil kaynaktan 0 maç döndü; şema değişmiş olabilir.")

        records: list[FixtureRecord] = []
        for ev in events:
            try:
                # Yalnızca futbol (sid/sportId == 1 veya belirtilmemiş)
                sport_id = ev.get("sid") or ev.get("sportId") or 1
                if int(sport_id) != 1:
                    continue

                match_id = str(ev.get("i") or ev.get("id") or ev.get("eid"))
                home_name = str(ev.get("hn") or ev.get("homeTeam") or "").strip()
                away_name = str(ev.get("an") or ev.get("awayTeam") or "").strip()
                league_name = str(ev.get("cn") or ev.get("competitionName") or "Diğer").strip()

                ts = ev.get("d") or ev.get("kickoff") or ev.get("startDate")
                if isinstance(ts, (int, float)):
                    kickoff = datetime.fromtimestamp(
                        ts / 1000 if ts > 1e12 else ts, tz=timezone.utc
                    )
                elif isinstance(ts, str):
                    kickoff = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                else:
                    kickoff = datetime.now(timezone.utc)

                if home_name and away_name:
                    records.append(
                        FixtureRecord(
                            source_match_id=match_id,
                            source_name=self.name,
                            league_name=league_name,
                            home_team_raw=home_name,
                            away_team_raw=away_name,
                            kickoff_utc=kickoff,
                        )
                    )
            except Exception as exc:
                logger.debug("Maç parse atlandı: %s", exc)
        return records

    def fetch_odds(self) -> dict[str, OddsRecord]:
        payload = self._get_raw_payload()
        events = self._extract_events(payload)
        odds_map: dict[str, OddsRecord] = {}
        for ev in events:
            try:
                match_id = str(ev.get("i") or ev.get("id") or ev.get("eid"))
                markets = ev.get("m") or ev.get("markets") or []
                h_odd = d_odd = a_odd = o25 = u25 = None
                for m in markets:
                    outcomes = m.get("o") or m.get("outcomes") or []
                    m_type = str(m.get("t") or m.get("type") or "")
                    if m_type in ("1", "1X2", "MS") and len(outcomes) >= 3:
                        h_odd = float(outcomes[0].get("odd", 0) or 0) or None
                        d_odd = float(outcomes[1].get("odd", 0) or 0) or None
                        a_odd = float(outcomes[2].get("odd", 0) or 0) or None
                    elif m_type in ("2.5", "OU_2_5") and len(outcomes) >= 2:
                        u25 = float(outcomes[0].get("odd", 0) or 0) or None
                        o25 = float(outcomes[1].get("odd", 0) or 0) or None
                odds_map[match_id] = OddsRecord(
                    source_match_id=match_id,
                    source_name=self.name,
                    home_odds=h_odd,
                    draw_odds=d_odd,
                    away_odds=a_odd,
                    over_2_5_odds=o25,
                    under_2_5_odds=u25,
                )
            except Exception as exc:
                logger.debug("Oran parse atlandı: %s", exc)
        return odds_map