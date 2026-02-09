from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from . import get_model

logger = logging.getLogger(__name__)


@dataclass
class IssueMetadata:
    severity_score: float
    priority_score: float
    extracted_locations: list[str]
    high_priority_reasons: list[str]


SEVERITY_KEYWORDS = {
    "high": {"collapsed", "major", "serious", "critical", "urgent"},
    "medium": {"broken", "damage", "damaged", "blocked", "overflow"},
    "low": {"slow", "minor", "crack", "noise"},
}

LOCATION_PATTERN = re.compile(r"\b(?:on|at|near)\s+([A-Za-z0-9\s]+)")


def extract_metadata(*texts: str) -> IssueMetadata:
    """
    Extract severity, priority, and location metadata using trained ML model with fallback to heuristics.

    Args:
        *texts: Variable number of text inputs (title, description, location, etc.)

    Returns:
        IssueMetadata with severity_score, priority_score, extracted_locations, and high_priority_reasons
    """
    # Try to use trained model first
    model = get_model("severity_regressor")

    if model is not None:
        try:
            # Combine all texts
            combined_text = " ".join(t for t in texts if t)

            if not combined_text.strip():
                return IssueMetadata(0.3, 0.5, [], [])

            # Preprocess text (same as training)
            processed_text = _preprocess_text(combined_text)

            # Make prediction
            severity_score = model.predict([processed_text])[0]

            # Clip to valid range [0, 1]
            severity_score = max(0.0, min(1.0, severity_score))

            # Derive priority and reasons
            priority_score = _calculate_priority(severity_score)
            reasons = _extract_reasons(combined_text.lower(), severity_score)
            locations = _extract_locations(combined_text)

            logger.debug(
                f"ML severity prediction: {severity_score:.3f} (priority: {priority_score:.3f})"
            )

            return IssueMetadata(
                severity_score=round(severity_score, 2),
                priority_score=round(priority_score, 2),
                extracted_locations=locations,
                high_priority_reasons=reasons,
            )

        except Exception as e:
            logger.warning(
                f"ML model prediction failed: {e}, using heuristic fallback"
            )

    # Fallback to heuristic extractor
    return _heuristic_extract_metadata(*texts)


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


def _calculate_priority(severity_score: float) -> float:
    """
    Calculate priority score from severity.

    Args:
        severity_score: Base severity score (0.0-1.0)

    Returns:
        Priority score (0.0-1.0)
    """
    # Simple transformation: priority is slightly higher than severity
    priority = severity_score + 0.1
    return min(1.0, priority)


def _extract_reasons(text: str, severity_score: float) -> list[str]:
    """
    Extract high-priority reasons from text and severity score.

    Args:
        text: Input text (lowercase)
        severity_score: Predicted severity score

    Returns:
        List of reasons why issue is high priority
    """
    reasons = []

    if severity_score >= 0.75:
        reasons.append("High severity score predicted by ML model")

    for level, keywords in SEVERITY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text and level in ["high", "medium"]:
                reasons.append(f"Keyword '{keyword}' indicates {level} severity")

    return reasons


def _extract_locations(text: str) -> list[str]:
    """
    Extract location mentions from text.

    Args:
        text: Input text

    Returns:
        List of extracted location strings
    """
    matches = LOCATION_PATTERN.findall(text)
    return [match.strip() for match in matches]


def _heuristic_extract_metadata(*texts: str) -> IssueMetadata:
    """
    Heuristic metadata extractor (original implementation).

    Args:
        *texts: Variable number of text inputs

    Returns:
        IssueMetadata
    """
    content = " ".join(t.lower() for t in texts if t)

    severity_score = 0.3
    high_priority_reasons: list[str] = []

    for level, keywords in SEVERITY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in content:
                adjustment = {"high": 0.6, "medium": 0.3, "low": 0.1}[level]
                severity_score = max(severity_score, adjustment + 0.4)
                high_priority_reasons.append(f"Keyword '{keyword}' indicates {level} severity")

    priority_score = min(1.0, severity_score + 0.2 * len(high_priority_reasons))

    extracted_locations = [match.strip() for match in LOCATION_PATTERN.findall(content)]

    return IssueMetadata(
        severity_score=round(severity_score, 2),
        priority_score=round(priority_score, 2),
        extracted_locations=extracted_locations,
        high_priority_reasons=high_priority_reasons,
    )
