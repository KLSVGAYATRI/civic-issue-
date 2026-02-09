"""
ML module for civic issues classification and analysis.

This module provides:
- Department classification (trained model with heuristic fallback)
- Severity/priority scoring (trained model with heuristic fallback)
- Sensitivity detection (trained model with heuristic fallback)

Models are loaded at application startup and cached in memory for fast inference.
"""

from __future__ import annotations

import logging
from pathlib import Path

# Global model registry
_models: dict[str, any] = {}
_models_loaded = False

MODEL_DIR = Path(__file__).parent / "models"

logger = logging.getLogger(__name__)


def load_models() -> bool:
    """
    Load all trained ML models into memory.

    This function is called during application startup to preload
    models for fast inference. If models fail to load, the application
    will gracefully fall back to heuristic-based predictions.

    Returns:
        True if models loaded successfully, False otherwise
    """
    global _models, _models_loaded

    if _models_loaded:
        logger.info("Models already loaded")
        return True

    if not MODEL_DIR.exists():
        logger.warning(f"Model directory not found: {MODEL_DIR}")
        logger.warning("Using heuristic-based predictions")
        return False

    try:
        import joblib

        # Load department classifier
        dept_classifier_path = MODEL_DIR / "department_classifier.pkl"
        if dept_classifier_path.exists():
            _models["dept_classifier"] = joblib.load(dept_classifier_path)
            logger.info("Loaded department classifier")
        else:
            logger.warning(
                f"Department classifier not found: {dept_classifier_path}"
            )

        # Load severity regressor
        severity_regressor_path = MODEL_DIR / "severity_regressor.pkl"
        if severity_regressor_path.exists():
            _models["severity_regressor"] = joblib.load(severity_regressor_path)
            logger.info("Loaded severity regressor")
        else:
            logger.warning(
                f"Severity regressor not found: {severity_regressor_path}"
            )

        # Load sensitivity detector
        sensitivity_detector_path = MODEL_DIR / "sensitivity_detector.pkl"
        if sensitivity_detector_path.exists():
            _models["sensitivity_detector"] = joblib.load(
                sensitivity_detector_path
            )
            logger.info("Loaded sensitivity detector")
        else:
            logger.warning(
                f"Sensitivity detector not found: {sensitivity_detector_path}"
            )

        _models_loaded = len(_models) > 0

        if _models_loaded:
            logger.info(f"Successfully loaded {len(_models)} ML models")
            return True
        else:
            logger.warning("No ML models loaded, using heuristics")
            return False

    except Exception as e:
        logger.error(f"Error loading ML models: {e}", exc_info=True)
        logger.warning("Falling back to heuristic-based predictions")
        _models.clear()
        return False


def get_model(name: str):
    """
    Get a loaded ML model by name.

    Args:
        name: Model name ('dept_classifier', 'severity_regressor', 'sensitivity_detector')

    Returns:
        Loaded model pipeline, or None if model not available
    """
    return _models.get(name)


def is_models_loaded() -> bool:
    """
    Check if ML models are loaded.

    Returns:
        True if models are loaded, False otherwise
    """
    return _models_loaded


def get_loaded_model_names() -> list[str]:
    """
    Get list of loaded model names.

    Returns:
        List of model names that are currently loaded
    """
    return list(_models.keys())
