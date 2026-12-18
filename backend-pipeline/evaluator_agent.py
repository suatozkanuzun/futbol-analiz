"""
Performans / Öz-Değerlendirme Ajanı (evaluator_agent.py)
- Her gün üretilen tahminleri public/prediction_history.json içinde saklar.
- HISTORY_SEED_URL ortam değişkeni tanımlıysa önceki yayın geçmişini oradan çekip birleştirir.
- Biten maçların skorlarını results.json ile eşleştirip gerçek 1X2 isabet oranı,
  Brier Score ve Log Loss hesaplar.
- Android uygulamasının Analiz sekmesiyle birebir uyumlu past_performance.json üretir.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

TR_CHAR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _norm(name: str) -> str:
    s = (name or "").translate(TR_CHAR_MAP).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(fc|sc|sk|fk|ac|as|cf|cd|ud|bk|jk|spor|kulubu|club)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_history(output_dir: Path) -> dict[str, Any]:
    local = _load_json_safe(output_dir / "prediction_history.json")
    if local.get("pending") or local.get("evaluated"):
        return local
    seed_url = os.getenv("HISTORY_SEED_URL", "").strip()
    if seed_url:
        try:
            r = requests.get(seed_url, timeout=12)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            logger.info("Önceki tahmin geçmişi okunamadı (ilk koşu olabilir): %s", exc)
    return {"pending": {}, "evaluated": {}}


def _outcome_1x2(hg: int, ag: int) -> str:
    if hg > ag:
        return "1"
    if hg < ag:
        return "2"
    return "X"


def _predicted_1x2(p1: float, px: float, p2: float) -> tuple[str, float]:
    best = max([("1", p1), ("X", px), ("2", p2)], key=lambda x: x[1])
    return best[0], round(best[1], 1)


def update_evaluation_history(
    output_dir: Path,
    matches_json: list[dict[str, Any]],
) -> dict[str, Any]:
    history = _load_history(output_dir)
    pending: dict[str, dict[str, Any]] = dict(history.get("pending") or {})
    evaluated: dict[str, dict[str, Any]] = dict(history.get("evaluated") or {})

    # 1) Bugünkü analizli maçları pending listesine ekle (henüz sonuçlanmadıysa)
    for m in matches_json:
        if not m.get("analysis_available"):
            continue
        mid = str(m.get("match_id") or "")
        if not mid or mid in evaluated:
            continue
        probs = m.get("probabilities") or {}
        if probs.get("home_win") is None:
            continue
        pending[mid] = {
            "match_id": mid,
            "date_utc": m.get("kickoff_utc", ""),
            "league_name": m.get("league_name", ""),
            "home_team": (m.get("home_team") or {}).get("name", ""),
            "away_team": (m.get("away_team") or {}).get("name", ""),
            "home_win": float(probs.get("home_win") or 33.3),
            "draw": float(probs.get("draw") or 33.3),
            "away_win": float(probs.get("away_win") or 33.4),
            "data_completeness": m.get("data_completeness") or "stats_only",
            "confidence_score": int(round(float(m.get("confidence_score") or 50))),
        }

    # 2) results.json ile bekleyen tahminleri kontrol et
    results_payload = _load_json_safe(output_dir / "results.json")
    results_list = results_payload.get("results") or []
    res_index: dict[tuple[str, str], dict[str, Any]] = {}
    for r in results_list:
        hn = _norm(r.get("home_name", ""))
        an = _norm(r.get("away_name", ""))
        if hn and an:
            res_index[(hn, an)] = r

    newly_evaluated = 0
    for mid, item in list(pending.items()):
        key = (_norm(item.get("home_team", "")), _norm(item.get("away_team", "")))
        res = res_index.get(key)
        if not res:
            continue
        try:
            hg = int(res["home_goals"])
            ag = int(res["away_goals"])
        except Exception:
            continue

        actual = _outcome_1x2(hg, ag)
        p1 = max(0.01, min(0.98, item["home_win"] / 100.0))
        px = max(0.01, min(0.98, item["draw"] / 100.0))
        p2 = max(0.01, min(0.98, item["away_win"] / 100.0))
        pred_code, pred_prob = _predicted_1x2(item["home_win"], item["draw"], item["away_win"])

        y1, yx, y2 = (1.0 if actual == "1" else 0.0), (1.0 if actual == "X" else 0.0), (1.0 if actual == "2" else 0.0)
        brier = ((p1 - y1) ** 2 + (px - yx) ** 2 + (p2 - y2) ** 2) / 3.0
        p_actual = p1 if actual == "1" else (px if actual == "X" else p2)
        logloss = -math.log(max(1e-6, p_actual))

        evaluated[mid] = {
            "match_id": mid,
            "date_utc": item["date_utc"],
            "league_name": item["league_name"],
            "home_team": item["home_team"],
            "away_team": item["away_team"],
            "final_score": f"{hg}-{ag}",
            "predicted_outcome": pred_code,
            "predicted_prob": pred_prob,
            "actual_outcome": actual,
            "is_hit_1x2": pred_code == actual,
            "confidence_score": int(item["confidence_score"]),
            "data_completeness": item.get("data_completeness", "stats_only"),
            "brier": round(brier, 4),
            "log_loss": round(logloss, 4),
        }
        del pending[mid]
        newly_evaluated += 1

    # 3) Eski pending kayıtlarını temizle (10 günden eski sonuçsuz maçları düşür)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    pending = {k: v for k, v in pending.items() if (v.get("date_utc") or "") >= cutoff}

    # En yeni değerlendirilen son 200 maçı sakla
    eval_sorted = sorted(
        evaluated.values(),
        key=lambda x: x.get("date_utc", ""),
        reverse=True,
    )[:200]
    evaluated_trimmed = {r["match_id"]: r for r in eval_sorted}

    now_iso = datetime.now(timezone.utc).isoformat()
    (output_dir / "prediction_history.json").write_text(
        json.dumps({"updated_at": now_iso, "pending": pending, "evaluated": evaluated_trimmed}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total = len(eval_sorted)
    if total > 0:
        avg_brier = round(sum(r.get("brier", 0.25) for r in eval_sorted) / total, 4)
        avg_ll = round(sum(r.get("log_loss", 1.1) for r in eval_sorted) / total, 4)
        hits = sum(1 for r in eval_sorted if r.get("is_hit_1x2"))
        hit_rate = round(hits * 100.0 / total, 1)
    else:
        avg_brier = 0.0
        avg_ll = 0.0
        hit_rate = 0.0

    # Android PastPerformanceDto şeması
    past_records = [
        {
            "match_id": r["match_id"],
            "date_utc": r["date_utc"],
            "league_name": r["league_name"],
            "home_team": r["home_team"],
            "away_team": r["away_team"],
            "final_score": r["final_score"],
            "predicted_outcome": r["predicted_outcome"],
            "predicted_prob": float(r["predicted_prob"]),
            "actual_outcome": r["actual_outcome"],
            "is_hit_1x2": bool(r["is_hit_1x2"]),
            "confidence_score": int(r["confidence_score"]),
        }
        for r in eval_sorted[:100]
    ]
    past_payload = {
        "updated_at": now_iso,
        "summary": {
            "total_evaluated": total,
            "brier_score": avg_brier,
            "log_loss": avg_ll,
            "hit_rate_1x2": hit_rate,
        },
        "records": past_records,
    }
    (output_dir / "past_performance.json").write_text(
        json.dumps(past_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    diag = {
        "pending_count": len(pending),
        "total_evaluated": total,
        "newly_evaluated": newly_evaluated,
        "hit_rate_1x2": hit_rate,
        "brier_score": avg_brier,
        "log_loss": avg_ll,
    }
    logger.info(
        "Öz-Değerlendirme ajanı: Bekleyen=%d | Toplam Değerlendirilen=%d (Yeni=%d) | 1X2 İsabet=%%%s | Brier=%s",
        len(pending), total, newly_evaluated, hit_rate, avg_brier,
    )
    return diag
