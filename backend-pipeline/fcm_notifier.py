"""
Aşama 6: Firebase Cloud Messaging (FCM) Bildirim Gönderici + Yasaklı İfade Filtresi
- Sabah 'Günün analizleri hazır' bildirimi gönderir.
- Gönderim öncesi tüm metinleri yasaklı bahis/iddaa kelimelerine karşı tarar.
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

BANNED_WORDS = (
    "iddaa", "bahis", "kupon", "banko", "garanti", "kesin kazanç",
    "misli", "nesine", "bilyoner", "tuttur", "oley", "oran şikesi",
)


def assert_policy_safe_text(text: str) -> str:
    low = text.lower()
    for word in BANNED_WORDS:
        if word in low:
            raise ValueError(f"Politika ihlali: Yasaklı ifade tespit edildi -> '{word}'")
    return text


class FcmTopicNotifier:
    """Firebase Admin SDK ile konu (topic) bazlı bildirim gönderir."""

    def __init__(self) -> None:
        self._initialized = False
        sa_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        if sa_json:
            try:
                import firebase_admin
                from firebase_admin import credentials

                if not firebase_admin._apps:
                    cred = credentials.Certificate(json.loads(sa_json))
                    firebase_admin.initialize_app(cred)
                self._initialized = True
            except Exception as exc:
                logger.warning("Firebase Admin başlatılamadı: %s", exc)

    def send_daily_ready(self, match_count: int, featured_count: int) -> bool:
        title = "Günün Maç İstatistikleri Hazır"
        body = (
            f"Bugün için {match_count} maçın form ve istatistik görünümü güncellendi "
            f"({featured_count} öne çıkan analiz). Tahminler olasılıktır, kesinlik içermez. 18+"
        )
        assert_policy_safe_text(title)
        assert_policy_safe_text(body)

        if not self._initialized:
            logger.info("FCM kimlik bilgisi yok; bildirim simüle edildi: %s", body)
            return False

        from firebase_admin import messaging

        msg = messaging.Message(
            notification=messaging.Notification(title=title, body=body),
            topic="daily_analysis",
            data={"screen": "home", "mode": "B"},
        )
        resp = messaging.send(msg)
        logger.info("FCM bildirimi gönderildi: %s", resp)
        return True
