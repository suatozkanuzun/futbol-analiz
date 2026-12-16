"""
Veri katmanı temel veri modelleri ve soyut sağlayıcı (Provider) arayüzleri.
Tüm veri kaynakları bu ortak sözleşmeyi uygular; kaynaklar arası geçiş şeffaftır.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class FixtureRecord:
    """Kaynak bağımsız standart maç kaydı (marka/bahis unsuru içermez)."""
    source_match_id: str
    source_name: str
    league_name: str
    home_team_raw: str
    away_team_raw: str
    kickoff_utc: datetime
    status: str = "SCHEDULED"  # SCHEDULED | LIVE | FINISHED | POSTPONED
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    home_canonical_id: Optional[str] = None
    away_canonical_id: Optional[str] = None


@dataclass
class OddsRecord:
    """
    Yalnızca arka plan model kalibrasyonu ve Gelişmiş Mod (varsayılan kapalı)
    için kullanılan ham piyasa olasılık/oran verisi.
    """
    source_match_id: str
    source_name: str
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    over_2_5_odds: Optional[float] = None
    under_2_5_odds: Optional[float] = None
    btts_yes_odds: Optional[float] = None
    btts_no_odds: Optional[float] = None
    captured_at_utc: datetime = field(default_factory=datetime.utcnow)

    def to_implied_probabilities_no_margin(self) -> Optional[dict[str, float]]:
        """1X2 oranlarından bahis marjını (overround) çıkararak saf piyasa olasılığı üretir."""
        if not (self.home_odds and self.draw_odds and self.away_odds):
            return None
        if min(self.home_odds, self.draw_odds, self.away_odds) <= 1.0:
            return None
        raw_h = 1.0 / self.home_odds
        raw_d = 1.0 / self.draw_odds
        raw_a = 1.0 / self.away_odds
        total = raw_h + raw_d + raw_a
        return {
            "home": round((raw_h / total) * 100.0, 2),
            "draw": round((raw_d / total) * 100.0, 2),
            "away": round((raw_a / total) * 100.0, 2),
        }


class ProviderError(RuntimeError):
    """Sağlayıcı erişim, engel veya şema değişikliği hatası."""


class FixtureProvider(ABC):
    """Fikstür sağlayıcı arayüzü."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Sağlayıcı adı (loglama için)."""

    @abstractmethod
    def fetch_fixtures(self) -> list[FixtureRecord]:
        """Günün ve yaklaşan futbol maçlarını döndürür."""


class OddsProvider(ABC):
    """Oran / piyasa verisi sağlayıcı arayüzü."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Sağlayıcı adı."""

    @abstractmethod
    def fetch_odds(self) -> dict[str, OddsRecord]:
        """source_match_id -> OddsRecord eşlemesini döndürür."""
