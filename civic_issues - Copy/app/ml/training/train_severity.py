"""
Train severity scoring model.

This script trains a regression model to predict severity scores
for civic issues based on the issue description.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

# Paths
BASE_DIR = Path(__file__).parent.parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "app" / "ml" / "models"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test datasets."""
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    print(f"Loading data from {DATA_DIR}...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"Train set: {len(train_df):,} records")
    print(f"Test set: {len(test_df):,} records")

    return train_df, test_df


def build_pipeline() -> Pipeline:
    """
    Build ML pipeline for severity scoring.

    Pipeline:
    1. TF-IDF Vectorization (text → numerical features)
    2. GradientBoostingRegressor (handles non-linear patterns)
    """
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=3000,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "regressor",
                GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    verbose=0,
                ),
            ),
        ]
    )

    return pipeline


def train_model(train_df: pd.DataFrame) -> Pipeline:
    """
    Train the severity scoring model.

    Args:
        train_df: Training DataFrame

    Returns:
        Trained pipeline
    """
    X_train = train_df["processed_text"]
    y_train = train_df["severity_score"]

    print("\n" + "=" * 60)
    print("Training Severity Scoring Model")
    print("=" * 60)

    pipeline = build_pipeline()

    # Cross-validation (using negative MSE as scoring metric)
    print("Performing 5-fold cross-validation...")
    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )

    # Convert negative MSE to positive RMSE
    cv_rmse = (-cv_scores) ** 0.5
    print(f"Cross-validation RMSE scores: {cv_rmse}")
    print(f"Mean CV RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std():.4f})")

    # Train on full training set
    print("Training on full training set...")
    pipeline.fit(X_train, y_train)

    # Train set performance
    train_pred = pipeline.predict(X_train)
    train_rmse = root_mean_squared_error(y_train, train_pred)
    train_mae = mean_absolute_error(y_train, train_pred)
    train_r2 = r2_score(y_train, train_pred)

    print(f"\nTraining Set Performance:")
    print(f"  RMSE: {train_rmse:.4f}")
    print(f"  MAE: {train_mae:.4f}")
    print(f"  R²: {train_r2:.4f}")

    return pipeline


def evaluate_model(pipeline: Pipeline, test_df: pd.DataFrame) -> dict:
    """
    Evaluate the trained model on test set.

    Args:
        pipeline: Trained model pipeline
        test_df: Test DataFrame

    Returns:
        Dictionary with evaluation metrics
    """
    X_test = test_df["processed_text"]
    y_test = test_df["severity_score"]

    print("\n" + "=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    # Make predictions
    y_pred = pipeline.predict(X_test)

    # Clip predictions to valid range [0, 1]
    y_pred = y_pred.clip(0, 1)

    # Calculate metrics
    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\nTest Set Performance:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")

    # Analyze prediction distribution
    print(f"\nPrediction Statistics:")
    print(f"  Min: {y_pred.min():.4f}")
    print(f"  Max: {y_pred.max():.4f}")
    print(f"  Mean: {y_pred.mean():.4f}")
    print(f"  Std: {y_pred.std():.4f}")

    # Return metrics as dictionary
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pred_min": float(y_pred.min()),
        "pred_max": float(y_pred.max()),
        "pred_mean": float(y_pred.mean()),
    }


def save_model(pipeline: Pipeline, metrics: dict) -> None:
    """
    Save trained model and metadata.

    Args:
        pipeline: Trained model pipeline
        metrics: Evaluation metrics
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = MODEL_DIR / "severity_regressor.pkl"
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved to: {model_path}")

    # Save metadata
    metadata = {
        "model_type": "severity_regressor",
        "algorithm": "TF-IDF + GradientBoostingRegressor",
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "trained_date": pd.Timestamp.now().isoformat(),
    }

    metadata_path = MODEL_DIR / "severity_regressor_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to: {metadata_path}")


def main():
    """Main training function."""
    print("=" * 60)
    print("Severity Scoring Model Training Script")
    print("=" * 60)

    # Load data
    train_df, test_df = load_data()

    # Train model
    pipeline = train_model(train_df)

    # Evaluate
    metrics = evaluate_model(pipeline, test_df)

    # Save
    save_model(pipeline, metrics)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final Test RMSE: {metrics['rmse']:.4f}")
    print(f"Final Test R²: {metrics['r2']:.4f}")


if __name__ == "__main__":
    main()
