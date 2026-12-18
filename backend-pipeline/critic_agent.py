"""
Eleştirmen / Kalibrasyon Ajanı (critic_agent.py)
- Model veya Gemini tarafından üretilmiş tüm analizli maçları denetler.
- Veri kalitesi (gerçek istatistik vs YZ tahmini), sıralama/form eksikliği ve
  RSS haber akışındaki risk sinyallerine (sakat, cezalı, teknik direktör, istifa vb.)
  bakarak güven puanını kalibre eder.
- Bülten katsayılarını ASLA kullanmaz.
- Günün Öne Çıkanları (featured_match_ids) seçimini yalnızca yüksek kaliteli,
  kalibre edilmiş maçlardan yapar.
"""
from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

RISK_KEYWORDS = (
    "sakat", "cezalı", "kırmızı kart", "ameliyat", "yok", "eksik",
    "istifa", "kovuldu", "teknik direktör", "görevden", "ayrıldı",
    "injury", "injured", "suspended", "out for", "sacked", "resign", "doubtful",
)


def _match_risk_headlines(home: str, away: str, headlines: list[str]) -> list[str]:
    if not headlines:
        return []
    tokens = [
        part for raw in (home, away)
        for part in re.split(r"\s+", raw.lower())
        if len(part) >= 4
    ]
    if not tokens:
        return []
    flagged = []
    for h in headlines:
        hl = h.lower()
        if any(t in hl for t in tokens) and any(kw in hl for kw in RISK_KEYWORDS):
            flagged.append(h[:120])
            if len(flagged) >= 2:
                break
    return flagged


def apply_critic_calibration(
    matches_json: list[dict[str, Any]],
    rss_headlines: list[str],
    top_featured: int = 5,
) -> tuple[list[str], dict[str, Any]]:
    """
    Tüm analiz edilmiş maçların güven puanlarını denetleyip kalibre eder.
    Döndürür: (featured_match_ids, critic_diagnostics)
    """
    flagged_count = 0
    news_risk_count = 0
    ai_capped_count = 0

    for m in matches_json:
        if not m.get("analysis_available"):
            continue
        conf = float(m.get("confidence_score") or 40.0)
        dc = m.get("data_completeness") or "stats_only"
        ht = m.get("home_team") or {}
        at = m.get("away_team") or {}
        probs = m.get("probabilities") or {}
        hw = float(probs.get("home_win") or 33.3)
        dr = float(probs.get("draw") or 33.3)
        aw = float(probs.get("away_win") or 33.3)

        flags: list[str] = []
        delta = 0.0

        # 1) Kaynak kalitesi kalibrasyonu
        if dc == "ai_estimated":
            if conf > 62.0:
                conf = 62.0
                ai_capped_count += 1
            flags.append("canlı_istatistik_yok")
        else:
            has_h_meta = ht.get("league_rank") is not None and (ht.get("form_last_5") not in (None, "", "-"))
            has_a_meta = at.get("league_rank") is not None and (at.get("form_last_5") not in (None, "", "-"))
            if has_h_meta and has_a_meta:
                delta += 4.0  # Tam veri ödülü
            elif not has_h_meta and not has_a_meta:
                delta -= 5.0
                flags.append("eksik_form_sıra")

        # 2) Çok yakın / belirsiz 1X2 dağılımında aşırı güveni kırp
        spread = max(hw, dr, aw) - min(hw, dr, aw)
        if spread < 10.0 and conf > 55.0:
            delta -= 4.0
            flags.append("çok_dengeli_maç")

        # 3) Haber riski kontrolü (sakatlık, cezalı, TD değişikliği)
        risk_news = _match_risk_headlines(ht.get("name", ""), at.get("name", ""), rss_headlines)
        if risk_news:
            delta -= 6.0
            news_risk_count += 1
            flags.append("haber_riski")

        new_conf = round(max(25.0, min(88.0, conf + delta)), 1)
        m["confidence_score"] = new_conf

        if flags:
            flagged_count += 1
            # Yorum metnini kirletmeden kısa bir uyarı notu ekle (yalnızca ciddi risklerde)
            if "haber_riski" in flags:
                cur_sum = str(m.get("summary_tr") or "").strip()
                if "haber riski" not in cur_sum.lower():
                    m["summary_tr"] = f"{cur_sum} (Haber riski algılandı; güven düşürüldü.)".strip()

    # Öne çıkanları seç: önce gerçek istatistikli ve riski düşük maçlar
    def _rank_key(m: dict[str, Any]) -> tuple[int, float]:
        dc = m.get("data_completeness") or ""
        tier = 2 if dc in ("stats_only", "injury_verified") else 1
        return (tier, float(m.get("confidence_score") or 0.0))

    analyzed = [m for m in matches_json if m.get("analysis_available")]
    analyzed.sort(key=_rank_key, reverse=True)
    featured_ids = [m["match_id"] for m in analyzed[:top_featured]]

    diag = {
        "evaluated_matches": len(analyzed),
        "flagged_count": flagged_count,
        "news_risk_count": news_risk_count,
        "ai_capped_count": ai_capped_count,
        "featured_count": len(featured_ids),
    }
    logger.info(
        "Eleştirmen ajanı tamamlandı: %d maç denetlendi, %d uyarı, %d haber riski.",
        len(analyzed), flagged_count, news_risk_count,
    )
    return featured_ids, diag
