from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable

from . import get_model

logger = logging.getLogger(__name__)


@dataclass
class DepartmentPrediction:
    department_name: str
    confidence: float
    matched_keywords: list[str]


KEYWORD_MAP: dict[str, set[str]] = {
    "Medical": {"hospital", "clinic", "doctor", "ambulance", "health", "medical", "emergency", "patient", "injury"},
    "Road": {"pothole", "road", "traffic", "signal", "street", "highway", "bridge", "pavement"},
    "Sanitation": {"trash", "garbage", "waste", "clean", "sanitation", "sewage", "dump", "litter"},
    "Fire": {"fire", "smoke", "burning", "hazard", "flame", "extinguisher", "fireman"},
    "Electricity": {"power", "electricity", "outage", "blackout", "wire", "transformer", "streetlight", "electrical"},
}

DEFAULT_DEPARTMENT = "Sanitation"


def predict_department(*texts: Iterable[str]) -> DepartmentPrediction:
    """
    Predict department using trained ML model with fallback to heuristics.

    Args:
        *texts: Variable number of text inputs (title, description, location, etc.)

    Returns:
        DepartmentPrediction with department_name, confidence, and matched_keywords
    """
    # Try to use trained model first
    model = get_model("dept_classifier")

    if model is not None:
        try:
            # Combine all texts
            combined_text = " ".join(t for t in texts if t)

            if not combined_text.strip():
                return DepartmentPrediction(DEFAULT_DEPARTMENT, 0.25, [])

            # Preprocess text (same as training)
            processed_text = _preprocess_text(combined_text)

            # Make prediction
            prediction = model.predict([processed_text])[0]

            # Calculate confidence: use predict_proba if available, else decision_function
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba([processed_text])[0]
                confidence = float(proba.max())
            elif hasattr(model, "decision_function"):
                decision = model.decision_function([processed_text])[0]
                # Convert decision function scores to pseudo-confidence via softmax
                import numpy as np
                exp_scores = np.exp(decision - np.max(decision))
                confidence = float(exp_scores.max() / exp_scores.sum())
            else:
                confidence = 0.8

            # Extract keywords for compatibility
            keywords = _extract_keywords(combined_text.lower(), prediction)

            logger.debug(
                f"ML prediction: {prediction} (confidence: {confidence:.3f})"
            )

            return DepartmentPrediction(
                department_name=prediction,
                confidence=confidence,
                matched_keywords=keywords,
            )

        except Exception as e:
            logger.warning(
                f"ML model prediction failed: {e}, using heuristic fallback"
            )

    # Fallback to heuristic classifier
    return _heuristic_predict_department(*texts)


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


def _extract_keywords(text: str, department: str) -> list[str]:
    """
    Extract matching keywords for a given department.

    Args:
        text: Input text (lowercase)
        department: Predicted department name

    Returns:
        List of matched keywords
    """
    if department not in KEYWORD_MAP:
        return []

    keywords = KEYWORD_MAP[department]
    matched = [kw for kw in keywords if kw in text]

    return matched


def _heuristic_predict_department(*texts: Iterable[str]) -> DepartmentPrediction:
    """
    Heuristic classifier that maps text inputs to department names (original implementation).

    Args:
        *texts: Variable number of text inputs

    Returns:
        DepartmentPrediction
    """
    all_text = " ".join(t.lower() for t in texts if t)
    keyword_hits: dict[str, list[str]] = {dept: [] for dept in KEYWORD_MAP}

    for dept, keywords in KEYWORD_MAP.items():
        hits = [kw for kw in keywords if kw in all_text]
        if hits:
            keyword_hits[dept].extend(hits)

    best_department, matched_keywords = _select_best_department(keyword_hits)

    if not matched_keywords:
        return DepartmentPrediction(DEFAULT_DEPARTMENT, 0.25, [])

    confidence = min(0.9, 0.3 + 0.1 * len(matched_keywords))
    return DepartmentPrediction(best_department, confidence, matched_keywords)


def _select_best_department(keyword_hits: dict[str, list[str]]) -> tuple[str, list[str]]:
    """
    Select best department from keyword hits.

    Args:
        keyword_hits: Dictionary of department → matched keywords

    Returns:
        Tuple of (best_department, matched_keywords)
    """
    best_department = DEFAULT_DEPARTMENT
    matched_keywords: list[str] = []

    for dept, hits in keyword_hits.items():
        if len(hits) > len(matched_keywords):
            best_department = dept
            matched_keywords = hits

    return best_department, matched_keywords
