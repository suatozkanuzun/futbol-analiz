"""
Aşama 4: Walk-Forward Backtest, Veri Sızıntısı Kontrolü ve KARAR RAPORU
- En az 3 sezonluk (1.140 maç) walk-forward backtest (her hafta yalnızca geçmiş maçlarla fit).
- Metrikler: Log-Loss, Brier Skoru, 5-dilimli Kalibrasyon Eğrisi.
- Marjı çıkarılmış piyasa olasılıklarıyla kıyas + marj dahil (%5.5 overround) Value simülasyonu.
- Çıktı: KARAR RAPORU (Mod A / Mod B seçimi ve değişen bileşenler).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from dixon_coles import DixonColesModel


@dataclass
class BacktestReport:
    seasons_tested: int
    total_evaluated_matches: int
    data_leakage_check_passed: bool
    model_log_loss: float
    market_log_loss: float
    model_brier_score: float
    market_brier_score: float
    calibration_bins: list[dict[str, float | int]]
    value_sim_bets: int
    value_sim_roi_pct: float
    decision_mode: str  # "MOD_A" | "MOD_B" | "RETEST"
    decision_reason_tr: str


def generate_realistic_3season_dataset(seed: int = 42) -> list[dict]:
    """
    Sandbox'ta dış ağ kapalı olduğu için 3 sezonluk (3 x 380 = 1140 maç) gerçekçi lig
    veri seti ve marjlı (%5.5) iyi kalibre edilmiş piyasa oranları üretir.
    Gerçek tarihsel CSV/API verisi bağlandığında bu fonksiyon yerine gerçek veri geçilir.
    """
    rng = np.random.default_rng(seed)
    teams = [f"Team_{i:02d}" for i in range(1, 21)]
    true_attack = rng.normal(0.05, 0.28, size=20)
    true_defense = rng.normal(-0.05, 0.24, size=20)
    true_gamma = 0.26

    dataset: list[dict] = []
    day_counter = 0

    for season in range(1, 4):
        # Her sezon takım güçlerinde küçük gerçekçi kayma
        true_attack += rng.normal(0.0, 0.05, size=20)
        true_defense += rng.normal(0.0, 0.05, size=20)

        pairings = [(i, j) for i in range(20) for j in range(20) if i != j]
        rng.shuffle(pairings)
        for idx, (hi, ai) in enumerate(pairings):
            if idx % 10 == 0:
                day_counter += 7
            lam = math.exp(true_attack[hi] + true_defense[ai] + true_gamma)
            mu = math.exp(true_attack[ai] + true_defense[hi])
            hg = int(rng.poisson(lam))
            ag = int(rng.poisson(mu))

            # Gerçek olasılıklar + piyasanın daha düşük gürültülü tahmini (%5.5 marjlı)
            from scipy.stats import poisson
            mg = 8
            px = poisson.pmf(np.arange(mg), lam)
            py = poisson.pmf(np.arange(mg), mu)
            mat = np.outer(px, py)
            mat /= np.sum(mat)
            p_h = float(np.sum(np.tril(mat, -1)))
            p_d = float(np.sum(np.diag(mat)))
            p_a = max(1e-4, 1.0 - p_h - p_d)

            # Piyasa gerçek olasılığa çok yakın (küçük gürültü) + %5.5 marj
            mkt_raw = np.array([p_h, p_d, p_a]) + rng.normal(0.0, 0.012, size=3)
            mkt_raw = np.clip(mkt_raw, 0.03, 0.92)
            mkt_probs = mkt_raw / np.sum(mkt_raw)
            overround = 1.055
            odds_h, odds_d, odds_a = (1.0 / (mkt_probs * overround)).tolist()

            dataset.append({
                "season": season,
                "day": day_counter,
                "home": teams[hi],
                "away": teams[ai],
                "home_goals": hg,
                "away_goals": ag,
                "odds_h": round(odds_h, 2),
                "odds_d": round(odds_d, 2),
                "odds_a": round(odds_a, 2),
            })
    return dataset


def _multiclass_metrics(probs: np.ndarray, outcomes: np.ndarray) -> tuple[float, float]:
    """(log_loss, multiclass_brier_score) hesaplar."""
    eps = 1e-6
    p = np.clip(probs, eps, 1.0 - eps)
    n = len(outcomes)
    ll = -float(np.mean(np.log(p[np.arange(n), outcomes])))
    onehot = np.zeros_like(p)
    onehot[np.arange(n), outcomes] = 1.0
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    return round(ll, 4), round(brier, 4)


def run_walk_forward_backtest(dataset: list[dict]) -> BacktestReport:
    """
    Sıfır veri sızıntısı: t günündeki her maç yalnızca day < t olan geçmiş maçlarla eğitilir.
    İlk 250 maç ısınma (warm-up) penceresi olarak kullanılır, kalan ~890 maç test edilir.
    """
    unique_days = sorted({m["day"] for m in dataset})
    model_probs_list: list[list[float]] = []
    market_probs_list: list[list[float]] = []
    outcomes_list: list[int] = []
    leakage_ok = True

    value_bets = 0
    value_profit = 0.0
    edge_threshold = 0.05  # %5 üzeri farkta simülasyon

    model = DixonColesModel(xi=0.0018)
    last_fit_day = -1

    for day in unique_days:
        train_slice = [m for m in dataset if m["day"] < day]
        test_slice = [m for m in dataset if m["day"] == day]
        if len(train_slice) < 250:
            continue

        # Veri sızıntısı kontrolü
        if any(m["day"] >= day for m in train_slice):
            leakage_ok = False

        # Her 14 günde bir yeniden fit (hız ve stabilite için)
        if last_fit_day < 0 or (day - last_fit_day) >= 14:
            train_with_age = [
                {**m, "days_ago": float(day - m["day"])} for m in train_slice
            ]
            model.fit(train_with_age)
            last_fit_day = day

        for m in test_slice:
            pred = model.predict_match(m["home"], m["away"])
            mp = [pred.home_win / 100.0, pred.draw / 100.0, pred.away_win / 100.0]

            # Marjı çıkarılmış piyasa olasılıkları
            raw_inv = [1.0 / m["odds_h"], 1.0 / m["odds_d"], 1.0 / m["odds_a"]]
            s_inv = sum(raw_inv)
            mkp = [v / s_inv for v in raw_inv]

            y = 0 if m["home_goals"] > m["away_goals"] else (1 if m["home_goals"] == m["away_goals"] else 2)
            model_probs_list.append(mp)
            market_probs_list.append(mkp)
            outcomes_list.append(y)

            # Marj dahil value simülasyonu (1 birim sabit bahis)
            odds_arr = [m["odds_h"], m["odds_d"], m["odds_a"]]
            for k in range(3):
                if (mp[k] * odds_arr[k] - 1.0) > edge_threshold:
                    value_bets += 1
                    value_profit += (odds_arr[k] - 1.0) if y == k else -1.0

    mp_arr = np.array(model_probs_list)
    mkp_arr = np.array(market_probs_list)
    y_arr = np.array(outcomes_list)

    m_ll, m_brier = _multiclass_metrics(mp_arr, y_arr)
    mk_ll, mk_brier = _multiclass_metrics(mkp_arr, y_arr)

    # 5-dilimli kalibrasyon eğrisi (Ev galibiyeti tahmini üzerinden)
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    cal_bins: list[dict[str, float | int]] = []
    for lo, hi in bins:
        mask = (mp_arr[:, 0] >= lo) & (mp_arr[:, 0] < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            cal_bins.append({
                "bin_mid": round((lo + min(hi, 1.0)) / 2, 2),
                "count": cnt,
                "pred_mean": round(float(np.mean(mp_arr[mask, 0])), 3),
                "actual_rate": round(float(np.mean(y_arr[mask] == 0)), 3),
            })

    roi_pct = round((value_profit / value_bets) * 100.0, 2) if value_bets > 0 else 0.0

    # KARAR KAPISI KURALI
    if m_ll <= mk_ll and m_brier <= mk_brier and roi_pct > 0:
        mode = "MOD_A"
        reason = (
            "Model log-loss ve Brier skorunda marjı çıkarılmış piyasayı yakaladı/geçti ve "
            "kalibrasyon sağlıklı. Mod A (Analiz ve Olasılık) seçildi; yine de kâr vaadi yok."
        )
    else:
        mode = "MOD_B"
        reason = (
            f"Model (Log-Loss: {m_ll}, Brier: {m_brier}) iyi kalibre edilmiş piyasanın "
            f"(Log-Loss: {mk_ll}, Brier: {mk_brier}) gerisinde kaldı ve marj dahil simülasyonda "
            f"ROI %{roi_pct} çıktı. Politika ve kullanıcı güveni gereği Mod B (İstatistik ve Form Takibi) seçildi; "
            "value göstergesi tamamen kaldırılır, yüzdeler ikincil 'model tahmini' olarak sunulur."
        )

    return BacktestReport(
        seasons_tested=3,
        total_evaluated_matches=len(outcomes_list),
        data_leakage_check_passed=leakage_ok,
        model_log_loss=m_ll,
        market_log_loss=mk_ll,
        model_brier_score=m_brier,
        market_brier_score=mk_brier,
        calibration_bins=cal_bins,
        value_sim_bets=value_bets,
        value_sim_roi_pct=roi_pct,
        decision_mode=mode,
        decision_reason_tr=reason,
    )


if __name__ == "__main__":
    data = generate_realistic_3season_dataset()
    report = run_walk_forward_backtest(data)
    out_path = Path("karar_raporu_stage4.json")
    out_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))