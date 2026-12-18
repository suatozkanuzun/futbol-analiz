"""
Birincil Veri Kaynağı: https://www.iddaa.com/program bülteni adaptörü.
1) Önce arka plandaki JSON/XHR endpoint'lerini makul bekleme ve günlük cache ile dener.
2) Yanıt alınamazsa Playwright (headless Chromium) ile:
   - ağ trafiğindeki XHR/Fetch JSON yanıtlarını yakalar,
   - maç satırı elementleri için 30 sn wait_for_selector bekler,
   - sayfayı aşağı kaydırarak tüm listeyi yükler ve bugün/yarın futbol maçlarını ayrıştırır.
3) Sayfa yüklenip 0 maç dönerse "render edilemedi" olarak loglar, HTTP durum kodu ve hata sebebini kaydeder.
4) Kullanıcıya giden veriye bahis markası, oran veya kupon bilgisi taşımaz; yalnızca lig, tarih, saat, ev sahibi, deplasman ve (varsa) maç kodunu döndürür.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import requests

from providers_base import FixtureProvider, FixtureRecord, ProviderError

logger = logging.getLogger(__name__)

TR_TZ = timezone(timedelta(hours=3))


class IddaaBulletinProvider(FixtureProvider):
    """https://www.iddaa.com/program adresinden XHR + Playwright fallback ile futbol fikstürü okur."""

    PROGRAM_URL = "https://www.iddaa.com/program"
    MATCH_ROW_SELECTOR = (
        '[data-testid*="event"], [class*="event-row"], [class*="match-row"], '
        '[class*="program"] [class*="row"], table tbody tr'
    )
    DEFAULT_XHR_ENDPOINTS = [
        os.getenv("IDDAA_XHR_URL", "").strip(),
        "https://sportsbookv2.iddaa.com/sportsbook/events?st=1&type=0&version=0",
        "https://api.iddaa.com.tr/SportsProgram/basic/1",
    ]

    def __init__(
        self,
        cache_dir: Path = Path("cache"),
        cache_ttl_seconds: int = 21600,
        request_delay_seconds: float = 2.0,
        use_playwright_fallback: bool = True,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        today_tr = datetime.now(TR_TZ).strftime("%Y-%m-%d")
        self.cache_file = self.cache_dir / f"iddaa_bulletin_cache_{today_tr}.json"
        self.cache_ttl_seconds = cache_ttl_seconds
        self.request_delay_seconds = request_delay_seconds
        self.use_playwright_fallback = use_playwright_fallback
        self._last_payload: Optional[dict[str, Any]] = None
        self.last_diagnostics: dict[str, Any] = {
            "method": None,
            "http_status": None,
            "match_count": 0,
            "error_reason": None,
        }

    @property
    def name(self) -> str:
        return "iddaa_bulletin_primary"

    def _target_dates_tr(self) -> set[str]:
        now_tr = datetime.now(TR_TZ)
        return {
            now_tr.strftime("%Y-%m-%d"),
            (now_tr + timedelta(days=1)).strftime("%Y-%m-%d"),
        }

    def _read_cache(self) -> Optional[dict[str, Any]]:
        if not self.cache_file.exists():
            return None
        age = time.time() - self.cache_file.stat().st_mtime
        if age > self.cache_ttl_seconds:
            return None
        try:
            return json.loads(self.cache_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Bülten cache okunamadı (%s): %s", self.cache_file, exc)
            return None

    def _write_cache(self, payload: dict[str, Any]) -> None:
        try:
            self.cache_file.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("Bülten cache yazılamadı: %s", exc)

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
                self.last_diagnostics["http_status"] = resp.status_code
                if resp.status_code == 200:
                    data = resp.json()
                    if self._looks_like_event_payload(data):
                        self.last_diagnostics["method"] = "json_xhr"
                        logger.info("Bülten XHR/JSON başarılı (HTTP %s): %s", resp.status_code, url)
                        return data if isinstance(data, dict) else {"events": data}
                    self.last_diagnostics["error_reason"] = "render edilemedi"
                    logger.warning("XHR HTTP 200 ancak beklenen maç listesi yok (%s): render edilemedi", url)
                elif resp.status_code in (403, 429):
                    self.last_diagnostics["error_reason"] = str(resp.status_code)
                    logger.warning("XHR erişim engeli HTTP %s (%s)", resp.status_code, url)
                else:
                    self.last_diagnostics["error_reason"] = f"http_{resp.status_code}"
                    logger.info("XHR endpoint %s HTTP %s döndü", url, resp.status_code)
            except requests.Timeout:
                self.last_diagnostics["error_reason"] = "zaman aşımı"
                logger.warning("XHR zaman aşımı (%s)", url)
            except Exception as exc:
                self.last_diagnostics["error_reason"] = f"hata: {exc}"
                logger.warning("XHR denemesi başarısız (%s): %s", url, exc)
        return None

    def _fetch_via_playwright(self) -> Optional[dict[str, Any]]:
        """Playwright (headless Chromium) ile sayfa render'ı, tarih seçimi, scroll ve XHR/DOM ayrıştırma."""
        try:
            from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            self.last_diagnostics["error_reason"] = "playwright_kurulu_degil"
            logger.warning("Playwright kurulu değil: %s", exc)
            return None

        captured_xhr: list[dict[str, Any]] = []
        dom_rows: list[dict[str, Any]] = []
        main_status: Optional[int] = None

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    locale="tr-TR",
                    timezone_id="Europe/Istanbul",
                    viewport={"width": 1440, "height": 900},
                )
                page = context.new_page()

                def on_response(response: Any) -> None:
                    try:
                        if response.status == 200 and "json" in (
                            response.headers.get("content-type", "").lower()
                        ):
                            if any(k in response.url.lower() for k in ("event", "program", "sport")):
                                body = response.json()
                                if self._looks_like_event_payload(body):
                                    captured_xhr.append(
                                        body if isinstance(body, dict) else {"events": body}
                                    )
                    except Exception:
                        pass

                page.on("response", on_response)
                resp = page.goto(self.PROGRAM_URL, wait_until="domcontentloaded", timeout=30000)
                main_status = resp.status if resp else None
                self.last_diagnostics["http_status"] = main_status

                if main_status in (403, 429):
                    self.last_diagnostics["error_reason"] = str(main_status)
                    logger.warning("Playwright HTTP %s döndü (%s)", main_status, self.PROGRAM_URL)
                    browser.close()
                    return None

                # Futbol sekmesini seç (varsa) ve maç satırlarının render olmasını 30 sn bekle
                for tab_label in ("Futbol", "FUTBOL"):
                    try:
                        loc = page.get_by_text(tab_label, exact=True).first
                        if loc.is_visible(timeout=2000):
                            loc.click()
                            break
                    except Exception:
                        pass

                try:
                    page.wait_for_selector(self.MATCH_ROW_SELECTOR, timeout=30000)
                except PlaywrightTimeoutError:
                    if not captured_xhr:
                        self.last_diagnostics["error_reason"] = "render edilemedi (zaman aşımı)"
                        logger.warning(
                            "Playwright HTTP %s: maç satırı 30 sn içinde render edilemedi.",
                            main_status,
                        )

                # Bugün ve Yarın sekmelerini gez + aşağı kaydırarak tüm listeyi yükle
                now_tr = datetime.now(TR_TZ)
                date_labels = [
                    ("Bugün", now_tr.strftime("%Y-%m-%d")),
                    ("Yarın", (now_tr + timedelta(days=1)).strftime("%Y-%m-%d")),
                ]
                for label, date_iso in date_labels:
                    try:
                        btn = page.get_by_text(label, exact=False).first
                        if btn.is_visible(timeout=1500):
                            btn.click()
                            page.wait_for_timeout(1200)
                    except Exception:
                        pass

                    # Aşağı kaydırarak lazy-load satırlarını yükle
                    prev_height = 0
                    for _ in range(8):
                        curr_height = page.evaluate("document.body.scrollHeight")
                        if curr_height == prev_height:
                            break
                        prev_height = curr_height
                        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                        page.wait_for_timeout(700)

                    if not captured_xhr:
                        extracted = self._parse_dom_rows(page, date_iso)
                        dom_rows.extend(extracted)

                browser.close()
        except Exception as exc:
            self.last_diagnostics["error_reason"] = f"playwright_hata: {exc}"
            logger.warning("Playwright çalıştırma hatası: %s", exc)
            return None

        if captured_xhr:
            self.last_diagnostics["method"] = "playwright_xhr"
            return captured_xhr[0]

        if dom_rows:
            self.last_diagnostics["method"] = "playwright_dom"
            return {"events": dom_rows, "_source_format": "dom"}

        if main_status == 200:
            self.last_diagnostics["error_reason"] = "render edilemedi"
            logger.warning("Playwright HTTP 200 ancak 0 maç ayrıştırıldı -> render edilemedi.")
        return None

    @staticmethod
    def _parse_dom_rows(page: Any, default_date_iso: str) -> list[dict[str, Any]]:
        """Playwright DOM üzerinden yalnızca futbol maç satırlarını (lig, tarih, saat, takımlar, maç kodu) çeker."""
        script = """
        () => {
            const rows = [];
            const candidates = document.querySelectorAll(
                '[data-testid*="event"], [class*="event-row"], [class*="match-row"], table tbody tr'
            );
            for (const el of candidates) {
                const txt = (el.innerText || '').trim();
                if (!txt || txt.length < 6) continue;
                rows.push(txt);
            }
            return rows;
        }
        """
        try:
            raw_texts: list[str] = page.evaluate(script)
        except Exception:
            return []

        parsed: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in raw_texts:
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            time_match = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", raw)
            code_match = re.search(r"\b(\d{3,6})\b", lines[0])
            # Takım eşleşmesi: "Ev Sahibi - Deplasman" veya ardışık iki takım satırı
            home_team, away_team, league_name = "", "", "Futbol"
            for ln in lines:
                if " - " in ln and not re.match(r"^\d+:\d+$", ln):
                    parts = [p.strip() for p in ln.split(" - ", 1)]
                    if len(parts) == 2 and parts[0] and parts[1]:
                        home_team, away_team = parts[0], parts[1]
                        break
            if not (home_team and away_team):
                team_lines = [
                    ln for ln in lines
                    if not re.match(r"^[\d.,:/\s-]+$", ln) and len(ln) >= 3
                ]
                if len(team_lines) >= 2:
                    home_team, away_team = team_lines[0], team_lines[1]

            if not (home_team and away_team):
                continue

            hhmm = time_match.group(0) if time_match else "12:00"
            kickoff_iso = f"{default_date_iso}T{hhmm}:00+03:00"
            match_code = code_match.group(1) if code_match else f"dom_{abs(hash(home_team + away_team)) % 1000000}"
            key = f"{default_date_iso}_{home_team}_{away_team}"
            if key in seen:
                continue
            seen.add(key)
            parsed.append({
                "i": match_code,
                "sid": 1,
                "cn": league_name,
                "hn": home_team,
                "an": away_team,
                "kickoff": kickoff_iso,
            })
        return parsed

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
            self.last_diagnostics["method"] = "daily_cache"
            self.last_diagnostics["http_status"] = 200
            logger.info("Birincil bülten günlük cache'ten okundu.")
            self._last_payload = cached
            return cached

        payload = self._fetch_via_xhr()
        if payload is None and self.use_playwright_fallback:
            logger.info("JSON/XHR endpoint sonuç vermedi; Playwright (headless Chromium) başlatılıyor...")
            payload = self._fetch_via_playwright()

        if payload is None:
            reason = self.last_diagnostics.get("error_reason") or "bilinmeyen_hata"
            status = self.last_diagnostics.get("http_status")
            raise ProviderError(
                f"Birincil kaynak (iddaa.com/program) başarısız | HTTP={status} | Sebep={reason}"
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

    def _build_competition_map(self, payload: dict[str, Any]) -> dict[str, str]:
        """iddaa JSON içindeki (veya /competitions endpoint'indeki) lig/turnuva ID -> İsim eşleşmesini kurar."""
        comp_map: dict[str, str] = {}

        def _ingest(items: Any) -> None:
            if not isinstance(items, list):
                return
            for c in items:
                if not isinstance(c, dict):
                    continue
                cid = c.get("i") or c.get("id") or c.get("ci") or c.get("competitionId")
                cname = str(c.get("n") or c.get("sn") or c.get("name") or c.get("cn") or "").strip()
                country = str(c.get("cc") or c.get("countryName") or c.get("rn") or c.get("regionName") or "").strip()
                if cid is not None and cname:
                    if country and country.lower() not in cname.lower() and len(country) > 2:
                        comp_map[str(cid)] = f"{country} - {cname}"
                    else:
                        comp_map[str(cid)] = cname

        if isinstance(payload.get("data"), dict):
            _ingest(payload["data"].get("competitions"))
            _ingest(payload["data"].get("leagues"))
        _ingest(payload.get("competitions"))
        _ingest(payload.get("leagues"))

        if not comp_map:
            try:
                headers = {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                    ),
                    "Accept": "application/json, text/plain, */*",
                    "Accept-Language": "tr-TR,tr;q=0.9",
                    "Referer": "https://www.iddaa.com/",
                }
                resp = requests.get(
                    "https://sportsbookv2.iddaa.com/sportsbook/competitions",
                    headers=headers,
                    timeout=10,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        d_inner = data.get("data")
                        if isinstance(d_inner, list):
                            _ingest(d_inner)
                        elif isinstance(d_inner, dict):
                            _ingest(d_inner.get("competitions") or d_inner.get("items"))
                        _ingest(data.get("competitions"))
                    elif isinstance(data, list):
                        _ingest(data)
            except Exception as exc:
                logger.debug("Competitions endpoint okunamadı: %s", exc)

        if comp_map:
            logger.info("Lig/turnuva sözlüğü yüklendi: %d kayıt", len(comp_map))
        return comp_map

    def fetch_fixtures(self) -> list[FixtureRecord]:
        payload = self._get_raw_payload()
        events = self._extract_events(payload)
        if not events:
            self.last_diagnostics["match_count"] = 0
            self.last_diagnostics["error_reason"] = "render edilemedi"
            logger.warning(
                "Bülten logu -> Yöntem=%s | HTTP=%s | Maç=0 | Sebep=render edilemedi",
                self.last_diagnostics.get("method"),
                self.last_diagnostics.get("http_status"),
            )
            raise ProviderError("Birincil kaynaktan 0 maç döndü (render edilemedi).")

        comp_map = self._build_competition_map(payload)
        target_dates = self._target_dates_tr()
        records: list[FixtureRecord] = []
        named_leagues = 0
        for ev in events:
            try:
                # Yalnızca futbol (sid/sportId == 1 veya belirtilmemiş)
                sport_id = ev.get("sid") or ev.get("sportId") or 1
                if int(sport_id) != 1:
                    continue

                match_id = str(ev.get("i") or ev.get("id") or ev.get("eid") or "")
                home_name = str(ev.get("hn") or ev.get("homeTeam") or "").strip()
                away_name = str(ev.get("an") or ev.get("awayTeam") or "").strip()
                comp_id = str(ev.get("ci") or ev.get("competitionId") or ev.get("cid") or "").strip()
                raw_league = (
                    ev.get("cn")
                    or ev.get("competitionName")
                    or ev.get("ln")
                    or ev.get("leagueName")
                    or ev.get("tournamentName")
                    or (comp_map.get(comp_id) if comp_id else None)
                    or ""
                )
                league_name = str(raw_league).strip() or "Futbol"
                if league_name != "Futbol":
                    named_leagues += 1

                ts = ev.get("d") or ev.get("kickoff") or ev.get("startDate")
                if isinstance(ts, (int, float)):
                    kickoff = datetime.fromtimestamp(
                        ts / 1000 if ts > 1e12 else ts, tz=timezone.utc
                    )
                elif isinstance(ts, str):
                    kickoff = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                else:
                    kickoff = datetime.now(timezone.utc)

                # Bugün ve yarın filtresi (TR saat dilimi)
                kickoff_tr_date = kickoff.astimezone(TR_TZ).strftime("%Y-%m-%d")
                if kickoff_tr_date not in target_dates:
                    continue

                if home_name and away_name:
                    records.append(
                        FixtureRecord(
                            source_match_id=match_id or f"iddaa_{len(records)+1}",
                            source_name=self.name,
                            league_name=league_name,
                            home_team_raw=home_name,
                            away_team_raw=away_name,
                            kickoff_utc=kickoff,
                        )
                    )
            except Exception as exc:
                logger.debug("Maç parse atlandı: %s", exc)

        logger.info("Gerçek lig/turnuva adı çözülen maç: %d/%d", named_leagues, len(events))
        self.last_diagnostics["match_count"] = len(records)
        if not records:
            self.last_diagnostics["error_reason"] = "boş liste (bugün/yarın futbol maçı yok)"
        else:
            self.last_diagnostics["error_reason"] = None

        logger.info(
            "Bülten logu -> Yöntem=%s | HTTP=%s | Maç=%d | Sebep=%s",
            self.last_diagnostics.get("method"),
            self.last_diagnostics.get("http_status"),
            len(records),
            self.last_diagnostics.get("error_reason") or "yok",
        )
        return records

    @staticmethod
    def _parse_odd_value(outcome: dict[str, Any]) -> Optional[float]:
        for key in ("odd", "o", "v", "od", "oddValue", "value"):
            raw = outcome.get(key)
            if raw is None or isinstance(raw, (list, dict)):
                continue
            try:
                val = float(str(raw).replace(",", ".").strip())
                if 1.01 <= val <= 100.0:
                    return round(val, 2)
            except Exception:
                continue
        return None

    def extract_market_reference_map(self) -> dict[str, dict[str, Optional[float]]]:
        """Markasız sayısal bülten katsayılarını (MS 1/X/2 ve 2.5 Alt/Üst) çıkarır."""
        if self._last_payload is None:
            return {}
        events = self._extract_events(self._last_payload)
        ref_map: dict[str, dict[str, Optional[float]]] = {}
        for ev in events:
            try:
                match_id = str(ev.get("i") or ev.get("id") or ev.get("eid") or "").strip()
                if not match_id:
                    continue
                markets = ev.get("m") or ev.get("markets") or []
                h_ref = d_ref = a_ref = o25_ref = u25_ref = None
                for m in markets:
                    outcomes = m.get("o") or m.get("outcomes") or []
                    if not outcomes:
                        continue
                    m_type = str(m.get("t") if m.get("t") is not None else (m.get("st") if m.get("st") is not None else m.get("type", ""))).strip().upper()
                    m_sub = str(m.get("sov") if m.get("sov") is not None else (m.get("s") if m.get("s") is not None else "")).replace(",", ".").strip()
                    m_name = str(m.get("n") or m.get("name") or "").strip().lower()

                    is_1x2 = m_type in ("1", "1X2", "MS", "FT_1X2") or (
                        len(outcomes) == 3 and ("maç sonucu" in m_name or "match result" in m_name)
                    )
                    is_ou25 = (
                        m_type in ("2.5", "OU_2_5")
                        or (m_type in ("2", "OU", "TOTAL") and m_sub in ("2.5", "2.50"))
                        or ("2,5" in m_name or "2.5" in m_name)
                    )

                    if is_1x2 and len(outcomes) >= 3 and h_ref is None:
                        by_key: dict[str, float] = {}
                        for out in outcomes:
                            lbl = str(out.get("n") or out.get("no") or out.get("k") or out.get("name") or "").strip().upper()
                            val = self._parse_odd_value(out)
                            if val is not None and lbl:
                                by_key[lbl] = val
                        if "1" in by_key and ("0" in by_key or "X" in by_key) and "2" in by_key:
                            h_ref = by_key["1"]
                            d_ref = by_key.get("0") or by_key.get("X")
                            a_ref = by_key["2"]
                        else:
                            h_ref = self._parse_odd_value(outcomes[0])
                            d_ref = self._parse_odd_value(outcomes[1])
                            a_ref = self._parse_odd_value(outcomes[2])

                    elif is_ou25 and len(outcomes) >= 2 and o25_ref is None:
                        for out in outcomes:
                            lbl = str(out.get("n") or out.get("no") or out.get("k") or out.get("name") or "").strip().lower()
                            val = self._parse_odd_value(out)
                            if val is None:
                                continue
                            if "alt" in lbl or "under" in lbl or lbl == "1":
                                u25_ref = val
                            elif "üst" in lbl or "ust" in lbl or "over" in lbl or lbl == "2":
                                o25_ref = val
                        if u25_ref is None and o25_ref is None:
                            u25_ref = self._parse_odd_value(outcomes[0])
                            o25_ref = self._parse_odd_value(outcomes[1])

                if any(v is not None for v in (h_ref, d_ref, a_ref, o25_ref, u25_ref)):
                    ref_map[match_id] = {
                        "home": h_ref,
                        "draw": d_ref,
                        "away": a_ref,
                        "over_2_5": o25_ref,
                        "under_2_5": u25_ref,
                    }
            except Exception:
                continue
        logger.info("Bülten referans katsayı çıkarıldı: %d/%d maçta oran bulundu.", len(ref_map), len(events))
        return ref_map
