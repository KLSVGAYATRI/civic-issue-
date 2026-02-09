from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from . import get_model

logger = logging.getLogger(__name__)


@dataclass
class SensitivityResult:
    is_sensitive: bool
    reason: str | None = None


SENSITIVE_KEYWORDS = {
    "personal safety": {"attack", "stalking", "threat", "assault", "violence"},
    "harassment": {"harassment", "harass", "abuse", "molest"},
    "domestic": {"domestic", "family", "spouse", "partner", "home"},
    "confidential": {"extortion", "bribe", "sensitive", "confidential"},
}


def detect_sensitivity(*texts: str) -> SensitivityResult:
    """
    Detect sensitive content using trained ML model with fallback to heuristics.

    Args:
        *texts: Variable number of text inputs (title, description, etc.)

    Returns:
        SensitivityResult with is_sensitive flag and optional reason
    """
    # Try to use trained model first
    model = get_model("sensitivity_detector")

    if model is not None:
        try:
            # Combine all texts
            combined_text = " ".join(t for t in texts if t)

            if not combined_text.strip():
                return SensitivityResult(False, None)

            # Preprocess text (same as training)
            processed_text = _preprocess_text(combined_text)

            # Make prediction
            prediction = model.predict([processed_text])[0]
            proba = model.predict_proba([processed_text])[0]

            is_sensitive = bool(prediction)
            confidence = proba[1] if is_sensitive else proba[0]

            # Extract reason if sensitive
            reason = None
            if is_sensitive:
                reason = _extract_reason(combined_text.lower())
                if not reason:
                    reason = f"ML model confidence: {confidence:.2f}"

            logger.debug(
                f"ML sensitivity prediction: {is_sensitive} (confidence: {confidence:.3f})"
            )

            return SensitivityResult(is_sensitive=is_sensitive, reason=reason)

        except Exception as e:
            logger.warning(
                f"ML model prediction failed: {e}, using heuristic fallback"
            )

    # Fallback to heuristic detector
    return _heuristic_detect_sensitivity(*texts)


def _preprocess_text(text: str) -> str:
    """
    Preprocess text (same preprocessing as training).

    Args:
        text: Raw text input

    Returns:
        Cleaned text
    """
    # Convert to lowercase
    text = text.lower()

    # Remove special characters but keep spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra whitespace
    text = " ".join(text.split())

    return text


def _extract_reason(text: str) -> str | None:
    """
    Extract reason for sensitivity detection from keyword matching.

    Args:
        text: Input text (lowercase)

    Returns:
        Reason string if match found, None otherwise
    """
    for reason, keywords in SENSITIVE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                return f"Matched keyword '{keyword}' in {reason}"

    return None


def _heuristic_detect_sensitivity(*texts: str) -> SensitivityResult:
    """
    Heuristic sensitivity detector (original implementation).

    Args:
        *texts: Variable number of text inputs

    Returns:
        SensitivityResult
    """
    lower_blob = " ".join(t.lower() for t in texts if t)

    for reason, keywords in SENSITIVE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in lower_blob:
                return SensitivityResult(True, f"Matched keyword '{keyword}' in {reason}")

    return SensitivityResult(False, None)
