"""
Aşama 4: Dixon-Coles Düzeltmeli Poisson Analiz Motoru
- Hücum gücü (alpha), savunma zaafiyeti (beta), ev avantajı (gamma), düşük skor korelasyonu (rho).
- Zaman ağırlıklı Maximum Likelihood Estimation (MLE, L-BFGS-B).
- Çıktılar: Ev/Beraberlik/Dep %, Alt/Üst 1.5-2.5-3.5 %, KG Var/Yok %, en olası 3 skor,
  güven skoru (0-100) ve 3-4 cümlelik Türkçe analiz özeti.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

logger = logging.getLogger(__name__)


@dataclass
class MatchPrediction:
    home_win: float
    draw: float
    away_win: float
    over_1_5: float
    over_2_5: float
    over_3_5: float
    btts_yes: float
    home_lambda: float
    away_lambda: float
    top_scores: list[dict[str, float | str]]
    confidence_score: int
    summary_tr: str


def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles (1997) düşük skor bağımlılık düzeltme faktörü."""
    if x == 0 and y == 0:
        return max(1.0 - lam * mu * rho, 1e-6)
    if x == 0 and y == 1:
        return max(1.0 + lam * rho, 1e-6)
    if x == 1 and y == 0:
        return max(1.0 + mu * rho, 1e-6)
    if x == 1 and y == 1:
        return max(1.0 - rho, 1e-6)
    return 1.0


class DixonColesModel:
    """Zaman ağırlıklı Dixon-Coles Poisson futbol tahmin modeli."""

    def __init__(self, xi: float = 0.0018, max_goals: int = 7) -> None:
        self.xi = xi
        self.max_goals = max_goals
        self.teams: list[str] = []
        self.team_idx: dict[str, int] = {}
        self.alpha: np.ndarray = np.array([])
        self.beta: np.ndarray = np.array([])
        self.gamma: float = 0.25
        self.rho: float = -0.05

    def fit(self, matches: list[dict]) -> None:
        """
        matches: [{"home": str, "away": str, "home_goals": int, "away_goals": int, "days_ago": float}]
        """
        teams = sorted({m["home"] for m in matches} | {m["away"] for m in matches})
        self.teams = teams
        self.team_idx = {t: i for i, t in enumerate(teams)}
        n_teams = len(teams)

        h_idx = np.array([self.team_idx[m["home"]] for m in matches], dtype=int)
        a_idx = np.array([self.team_idx[m["away"]] for m in matches], dtype=int)
        hg = np.array([m["home_goals"] for m in matches], dtype=int)
        ag = np.array([m["away_goals"] for m in matches], dtype=int)
        weights = np.exp(-self.xi * np.array([m.get("days_ago", 0.0) for m in matches], dtype=float))

        # Parametre vektörü: [alpha_0..n-1, beta_0..n-1, gamma, rho]
        x0 = np.zeros(2 * n_teams + 2, dtype=float)
        x0[2 * n_teams] = 0.25      # gamma (ev sahibi avantajı)
        x0[2 * n_teams + 1] = -0.05 # rho

        def neg_log_lik(params: np.ndarray) -> float:
            alpha = params[:n_teams]
            beta = params[n_teams : 2 * n_teams]
            gamma = params[2 * n_teams]
            rho = np.clip(params[2 * n_teams + 1], -0.25, 0.25)

            lam = np.exp(np.clip(alpha[h_idx] + beta[a_idx] + gamma, -3.0, 3.0))
            mu = np.exp(np.clip(alpha[a_idx] + beta[h_idx], -3.0, 3.0))

            ll_pois = hg * np.log(lam) - lam + ag * np.log(mu) - mu

            # Düşük skor düzeltmesi
            tau_vals = np.ones(len(matches), dtype=float)
            m00 = (hg == 0) & (ag == 0)
            m01 = (hg == 0) & (ag == 1)
            m10 = (hg == 1) & (ag == 0)
            m11 = (hg == 1) & (ag == 1)
            tau_vals[m00] = np.maximum(1.0 - lam[m00] * mu[m00] * rho, 1e-6)
            tau_vals[m01] = np.maximum(1.0 + lam[m01] * rho, 1e-6)
            tau_vals[m10] = np.maximum(1.0 + mu[m10] * rho, 1e-6)
            tau_vals[m11] = np.maximum(1.0 - rho, 1e-6)

            # L2 regülarizasyon (aşırı öğrenmeyi önler)
            reg = 0.01 * (np.sum(alpha ** 2) + np.sum(beta ** 2))
            # Ortalama alpha ~ 0 sabitleme cezası
            ident_penalty = 10.0 * (np.mean(alpha) ** 2)
            return -float(np.sum(weights * (ll_pois + np.log(tau_vals)))) + reg + ident_penalty

        res = minimize(neg_log_lik, x0, method="L-BFGS-B", options={"maxiter": 250})
        self.alpha = res.x[:n_teams] - np.mean(res.x[:n_teams])
        self.beta = res.x[n_teams : 2 * n_teams]
        self.gamma = float(res.x[2 * n_teams])
        self.rho = float(np.clip(res.x[2 * n_teams + 1], -0.25, 0.25))

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        home_adj: float = 1.0,
        away_adj: float = 1.0,
        home_display: Optional[str] = None,
        away_display: Optional[str] = None,
    ) -> MatchPrediction:
        h_a = self.alpha[self.team_idx[home_team]] if home_team in self.team_idx else 0.0
        h_b = self.beta[self.team_idx[home_team]] if home_team in self.team_idx else 0.0
        a_a = self.alpha[self.team_idx[away_team]] if away_team in self.team_idx else 0.0
        a_b = self.beta[self.team_idx[away_team]] if away_team in self.team_idx else 0.0

        lam = float(np.exp(np.clip(h_a + a_b + self.gamma, -2.5, 2.5))) * home_adj
        mu = float(np.exp(np.clip(a_a + h_b, -2.5, 2.5))) * away_adj

        mg = self.max_goals + 1
        mat = np.zeros((mg, mg), dtype=float)
        px = poisson.pmf(np.arange(mg), lam)
        py = poisson.pmf(np.arange(mg), mu)
        for i in range(mg):
            for j in range(mg):
                mat[i, j] = px[i] * py[j] * _tau(i, j, lam, mu, self.rho)
        mat /= np.sum(mat)

        home_win = float(np.sum(np.tril(mat, -1))) * 100.0
        draw = float(np.sum(np.diag(mat))) * 100.0
        away_win = max(0.0, 100.0 - home_win - draw)

        # Toplam gol ve KG Var olasılıkları
        over_1_5 = over_2_5 = over_3_5 = btts_yes = 0.0
        scores_flat: list[tuple[str, float]] = []
        for i in range(mg):
            for j in range(mg):
                p = float(mat[i, j]) * 100.0
                if i + j >= 2:
                    over_1_5 += p
                if i + j >= 3:
                    over_2_5 += p
                if i + j >= 4:
                    over_3_5 += p
                if i >= 1 and j >= 1:
                    btts_yes += p
                scores_flat.append((f"{i}-{j}", p))

        scores_flat.sort(key=lambda x: x[1], reverse=True)
        top_scores = [{"score": s, "probability": round(p, 1)} for s, p in scores_flat[:3]]

        # Güven skoru (0-100): en olası sonuç ile ikinci arasındaki ayrışma + veri varlığı
        sorted_1x2 = sorted([home_win, draw, away_win], reverse=True)
        margin = sorted_1x2[0] - sorted_1x2[1]
        in_model = (home_team in self.team_idx) and (away_team in self.team_idx)
        base_conf = 45 + min(45, int(margin * 1.1))
        conf = base_conf if in_model else min(base_conf, 52)

        h_lbl = home_display or home_team
        a_lbl = away_display or away_team
        summary_tr = self._generate_turkish_summary(
            h_lbl, a_lbl, home_win, draw, away_win, over_2_5, btts_yes, lam, mu, top_scores
        )

        return MatchPrediction(
            home_win=round(home_win, 1),
            draw=round(draw, 1),
            away_win=round(away_win, 1),
            over_1_5=round(over_1_5, 1),
            over_2_5=round(over_2_5, 1),
            over_3_5=round(over_3_5, 1),
            btts_yes=round(btts_yes, 1),
            home_lambda=round(lam, 2),
            away_lambda=round(mu, 2),
            top_scores=top_scores,
            confidence_score=int(np.clip(conf, 20, 95)),
            summary_tr=summary_tr,
        )

    @staticmethod
    def _generate_turkish_summary(
        home: str,
        away: str,
        hw: float,
        dr: float,
        aw: float,
        o25: float,
        btts: float,
        lam: float,
        mu: float,
        top_scores: list[dict[str, float | str]],
    ) -> str:
        if hw >= aw + 12:
            side_text = f"İstatistiksel modelde {home}, saha avantajı ve hücum üretkenliğiyle %{hw:.1f} galibiyet olasılığıyla öne çıkıyor."
        elif aw >= hw + 12:
            side_text = f"Deplasman ekibi {away}, son dönemdeki form grafiğiyle %{aw:.1f} kazanma olasılığıyla maçın favorisi görünüyor."
        else:
            side_text = f"{home} ile {away} arasındaki eşleşmede güç dengesi birbirine yakın (Ev %{hw:.1f} / Beraberlik %{dr:.1f} / Dep %{aw:.1f})."

        tempo_text = (
            f"Beklenen gol değerleri {home} için {lam:.2f}, {away} için {mu:.2f} seviyesinde; 2.5 Üst olasılığı %{o25:.1f}."
        )
        btts_text = (
            f"İki takımın da skor üretme ihtimali (KG Var) %{btts:.1f} olarak hesaplandı; en olası skor senaryosu {top_scores[0]['score']}."
        )
        return f"{side_text} {tempo_text} {btts_text}"
