"""
Canlı puan durumu / son maç verisi olmayan maçlar için şeffaf YZ destekli tahmin modülü.
- Yalnızca GEMINI_API_KEY tanımlıysa çalışır; anahtar yoksa sessizce boş döner (sahte veri üretmez).
- Bülten katsayılarını ASLA prompt'a vermez.
- Takım, lig, tarih ve ilgili RSS haber başlıklarını kullanarak 10'arlı gruplar halinde
  yapılandırılmış olasılık dağılımı ve kısa Türkçe gerekçe ister.
- Üretilen tüm kayıtlar data_completeness="ai_estimated" olarak işaretlenir.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)

GEMINI_MODEL_DEFAULT = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _post_gemini_with_retry(url: str, api_key: str, payload: dict[str, Any], label: str, max_attempts: int = 3):
    last_resp = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.post(url, params={"key": api_key}, json=payload, timeout=45)
        except Exception as exc:
            if attempt == max_attempts:
                logger.warning("%s istek hatası (%d/%d): %s", label, attempt, max_attempts, exc)
                return None
            time.sleep(2.5 * attempt)
            continue
        if resp.status_code == 200:
            return resp
        last_resp = resp
        if resp.status_code in (429, 500, 503, 504) and attempt < max_attempts:
            logger.info("%s geçici HTTP %s, %d/%d yeniden deneniyor...", label, resp.status_code, attempt, max_attempts)
            time.sleep(3.0 * attempt)
            continue
        break
    if last_resp is not None:
        logger.warning("%s HTTP %s: %s", label, last_resp.status_code, last_resp.text[:240])
    return None


def _poisson_pmf(lam: float, k: int) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _derive_scores_and_goals(h_lam: float, a_lam: float) -> dict[str, Any]:
    h_lam = max(0.35, min(3.6, float(h_lam)))
    a_lam = max(0.35, min(3.6, float(a_lam)))
    max_g = 6
    grid: list[tuple[str, float]] = []
    over_15 = 0.0
    over_25 = 0.0
    over_35 = 0.0
    btts = 0.0
    for i in range(max_g + 1):
        pi = _poisson_pmf(h_lam, i)
        for j in range(max_g + 1):
            pj = _poisson_pmf(a_lam, j)
            p = pi * pj
            grid.append((f"{i}-{j}", p))
            total = i + j
            if total >= 2:
                over_15 += p
            if total >= 3:
                over_25 += p
            if total >= 4:
                over_35 += p
            if i >= 1 and j >= 1:
                btts += p
    grid.sort(key=lambda x: x[1], reverse=True)
    top_scores = [{"score": s, "prob": round(p * 100.0, 1)} for s, p in grid[:3]]
    return {
        "over_1_5": round(min(98.0, max(5.0, over_15 * 100.0)), 1),
        "over_2_5": round(min(95.0, max(5.0, over_25 * 100.0)), 1),
        "over_3_5": round(min(90.0, max(2.0, over_35 * 100.0)), 1),
        "btts_yes": round(min(95.0, max(5.0, btts * 100.0)), 1),
        "home_lambda": round(h_lam, 2),
        "away_lambda": round(a_lam, 2),
        "top_scores": top_scores,
    }


def _match_news_for_fixture(home: str, away: str, headlines: list[str], limit: int = 3) -> list[str]:
    if not headlines:
        return []
    tokens = []
    for raw in (home, away):
        for part in re.split(r"\s+", raw.lower()):
            if len(part) >= 4:
                tokens.append(part)
    if not tokens:
        return []
    matched = []
    for h in headlines:
        hl = h.lower()
        if any(t in hl for t in tokens):
            matched.append(h[:140])
            if len(matched) >= limit:
                break
    return matched


def _safe_float(val: Any, default: float) -> float:
    try:
        v = float(val)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return default


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, list) else []
    except Exception:
        m = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def _call_gemini_batch(
    api_key: str,
    model: str,
    batch_items: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    prompt = (
        "Sen bir futbol istatistik ve maç analizi asistanısın. "
        "Aşağıdaki maçlar için canlı API puan durumu bulunmuyor; yalnızca takım/lig bilgisi, "
        "tarihsel futbol bilgisi ve (varsa) verilen RSS haber başlıklarını kullanarak "
        "gerçekçi, abartısız olasılık tahmini üret. Bahis oranı, kupon, garanti veya kesinlik "
        "ifadeleri ASLA kullanma. Haber başlığında olmayan bir sakatlığı uydurma.\n\n"
        "Her maç için yalnızca şu alanlara sahip bir JSON dizisi döndür:\n"
        "- match_id (string, girdideki ile birebir aynı)\n"
        "- home_win (number, 0-100)\n"
        "- draw (number, 0-100)\n"
        "- away_win (number, 0-100)\n"
        "- home_lambda (number, beklenen ev golü, 0.5-3.2)\n"
        "- away_lambda (number, beklenen dep golü, 0.5-3.2)\n"
        "- confidence_score (number, 30-68 arası mütevazı güven puanı; alt/bilinmeyen liglerde düşük tut)\n"
        "- summary_tr (string, en fazla 130 karakter Türkçe kısa gerekçe; canlı veri yoksa bunu dürüstçe belirt)\n\n"
        f"Maçlar:\n{json.dumps(batch_items, ensure_ascii=False)}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
        },
    }
    resp = _post_gemini_with_retry(url, api_key, payload, label="Gemini API")
    if resp is None:
        return {}

    try:
        body = resp.json()
        text = (
            body.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
    except Exception as exc:
        logger.warning("Gemini yanıt ayrıştırma hatası: %s", exc)
        return {}

    items = _extract_json_array(text)
    out: dict[str, dict[str, Any]] = {}
    for row in items:
        mid = str(row.get("match_id") or "").strip()
        if not mid:
            continue
        hw = max(5.0, min(90.0, _safe_float(row.get("home_win"), 38.0)))
        dr = max(5.0, min(60.0, _safe_float(row.get("draw"), 28.0)))
        aw = max(5.0, min(90.0, _safe_float(row.get("away_win"), 34.0)))
        total = hw + dr + aw
        if total <= 0:
            continue
        hw_n = round(hw * 100.0 / total, 1)
        dr_n = round(dr * 100.0 / total, 1)
        aw_n = round(max(0.1, 100.0 - hw_n - dr_n), 1)

        derived = _derive_scores_and_goals(
            _safe_float(row.get("home_lambda"), 1.35),
            _safe_float(row.get("away_lambda"), 1.15),
        )
        conf = round(max(30.0, min(68.0, _safe_float(row.get("confidence_score"), 42.0))), 1)
        raw_sum = str(row.get("summary_tr") or "").strip()
        if not raw_sum:
            raw_sum = "Canlı istatistik yok; takım ve lig profili üzerinden yapay zeka tahmini."
        summary = raw_sum if raw_sum.lower().startswith("yz ") else f"YZ Tahmini: {raw_sum}"

        out[mid] = {
            "probabilities": {
                "home_win": hw_n,
                "draw": dr_n,
                "away_win": aw_n,
                "over_1_5": derived["over_1_5"],
                "over_2_5": derived["over_2_5"],
                "over_3_5": derived["over_3_5"],
                "btts_yes": derived["btts_yes"],
                "expected_goals": {
                    "home_lambda": derived["home_lambda"],
                    "away_lambda": derived["away_lambda"],
                },
            },
            "top_scores": derived["top_scores"],
            "confidence_score": conf,
            "summary_tr": summary[:220],
        }
    return out


def predict_missing_matches_with_gemini(
    matches_without_stats: list[dict[str, Any]],
    rss_headlines: list[str],
    batch_size: int = 10,
    max_matches: Optional[int] = None,
) -> dict[str, dict[str, Any]]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.info("GEMINI_API_KEY tanımlı değil; YZ destekli tahmin adımı atlandı.")
        return {}
    if not matches_without_stats:
        return {}

    model = os.getenv("GEMINI_MODEL", GEMINI_MODEL_DEFAULT).strip() or GEMINI_MODEL_DEFAULT
    if max_matches is None:
        try:
            max_matches = int(os.getenv("GEMINI_MAX_MATCHES", "80"))
        except Exception:
            max_matches = 80
    targets = matches_without_stats[: max(0, max_matches)]
    if not targets:
        return {}

    logger.info("Gemini YZ tahmini başlatılıyor: %d maç (model=%s, batch=%d)", len(targets), model, batch_size)
    results: dict[str, dict[str, Any]] = {}
    for start in range(0, len(targets), batch_size):
        chunk = targets[start : start + batch_size]
        batch_items = []
        for m in chunk:
            h_name = m["home_team"]["name"]
            a_name = m["away_team"]["name"]
            batch_items.append(
                {
                    "match_id": m["match_id"],
                    "league": m["league_name"],
                    "kickoff_utc": m["kickoff_utc"],
                    "home": h_name,
                    "away": a_name,
                    "news": _match_news_for_fixture(h_name, a_name, rss_headlines),
                }
            )
        batch_out = _call_gemini_batch(api_key, model, batch_items)
        results.update(batch_out)

    logger.info("Gemini YZ tahmini tamamlandı: %d / %d maç üretildi.", len(results), len(targets))
    return results


def enrich_stats_matches_with_gemini(
    stats_matches: list[dict[str, Any]],
    rss_headlines: list[str],
    batch_size: int = 10,
    max_matches: Optional[int] = None,
) -> dict[str, str]:
    """
    Canlı istatistiği olan maçların sayısal model olasılıklarını (Dixon-Coles) bozmadan,
    puan durumu + son 5 form + H2H/gol beklentisi + RSS haber başlıklarını sentezleyip
    kısa, anlaşılır Türkçe YZ yorumu (summary_tr) üretir.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not stats_matches:
        return {}

    model = os.getenv("GEMINI_MODEL", GEMINI_MODEL_DEFAULT).strip() or GEMINI_MODEL_DEFAULT
    if max_matches is None:
        try:
            max_matches = int(os.getenv("GEMINI_ENRICH_MAX_MATCHES", "50"))
        except Exception:
            max_matches = 50
    targets = stats_matches[: max(0, max_matches)]
    if not targets:
        return {}

    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    summaries: dict[str, str] = {}

    for start in range(0, len(targets), batch_size):
        chunk = targets[start : start + batch_size]
        batch_items = []
        for m in chunk:
            ht = m.get("home_team", {})
            at = m.get("away_team", {})
            pr = m.get("probabilities") or {}
            xg = pr.get("expected_goals") or {}
            h_name = ht.get("name", "")
            a_name = at.get("name", "")
            batch_items.append(
                {
                    "match_id": m["match_id"],
                    "league": m.get("league_name", ""),
                    "home": h_name,
                    "away": a_name,
                    "home_rank": ht.get("league_rank"),
                    "home_points": ht.get("points"),
                    "home_form": ht.get("form_last_5"),
                    "away_rank": at.get("league_rank"),
                    "away_points": at.get("points"),
                    "away_form": at.get("form_last_5"),
                    "model_home_win": pr.get("home_win"),
                    "model_draw": pr.get("draw"),
                    "model_away_win": pr.get("away_win"),
                    "model_over_2_5": pr.get("over_2_5"),
                    "model_btts_yes": pr.get("btts_yes"),
                    "xg_home": xg.get("home_lambda"),
                    "xg_away": xg.get("away_lambda"),
                    "existing_note": m.get("summary_tr", ""),
                    "news": _match_news_for_fixture(h_name, a_name, rss_headlines),
                }
            )

        prompt = (
            "Sen bir futbol veri analistisin. Aşağıdaki maçların gerçek istatistikleri "
            "(sıra, puan, son 5 form, xG ve model olasılıkları) ile eşleşen haber başlıkları verilmiştir. "
            "Bülten oranı, bahis tavsiyesi, garanti veya kesinlik ifadeleri ASLA kullanma. "
            "Verilmeyen bir sakatlık/haber bilgisini UYDURMA.\n\n"
            "Her maç için verilen sayıları özetleyen, net ve doğal Türkçe bir kısa maç yorumu yaz.\n"
            "Sadece şu alanlara sahip bir JSON dizisi döndür:\n"
            "- match_id (string, girdideki ile birebir aynı)\n"
            "- summary_tr (string, en fazla 190 karakter, tek veya iki kısa cümle)\n\n"
            f"Maçlar:\n{json.dumps(batch_items, ensure_ascii=False)}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        try:
            resp = _post_gemini_with_retry(url, api_key, payload, label="Gemini yorum zenginleştirme")
            if resp is None:
                continue
            body = resp.json()
            text = (
                body.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            for row in _extract_json_array(text):
                mid = str(row.get("match_id") or "").strip()
                txt = str(row.get("summary_tr") or "").strip()
                if mid and txt:
                    summaries[mid] = txt[:240]
        except Exception as exc:
            logger.warning("Gemini yorum zenginleştirme hatası: %s", exc)

    logger.info("Gemini istatistikli maç yorumu tamamlandı: %d / %d maç.", len(summaries), len(targets))
    return summaries
