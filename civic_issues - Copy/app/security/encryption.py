from __future__ import annotations

import logging
from dataclasses import dataclass, field

from cryptography.fernet import Fernet, InvalidToken
from flask import current_app

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class EncryptionManager:
    key: bytes
    _fernet: Fernet = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._fernet = Fernet(self.key)

    def encrypt(self, value: str | None) -> bytes:
        if value is None:
            return b""
        return self._fernet.encrypt(value.encode("utf-8"))

    def decrypt(self, value: bytes | None) -> str | None:
        if not value:
            return None
        try:
            return self._fernet.decrypt(value).decode("utf-8")
        except InvalidToken:
            logger.warning("Unable to decrypt value; returning masked placeholder")
            return "***"


def get_encryption_manager() -> EncryptionManager:
    key = current_app.config.get("ENCRYPTION_KEY")
    if not key:
        key = Fernet.generate_key().decode("utf-8")
        current_app.config["ENCRYPTION_KEY"] = key
        logger.warning("Generated transient encryption key; configure ENCRYPTION_KEY for stability")
    if isinstance(key, str):
        key = key.encode("utf-8")
    return EncryptionManager(key)
