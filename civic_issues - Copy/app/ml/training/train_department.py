"""
Train department classification model.

This script trains a text classifier to predict which department
should handle a civic issue based on the issue description.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Paths
BASE_DIR = Path(__file__).parent.parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "app" / "ml" / "models"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test datasets."""
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {train_path}. "
            "Please run the preprocessing script first."
        )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test data not found at {test_path}. "
            "Please run the preprocessing script first."
        )

    print(f"Loading data from {DATA_DIR}...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Validate required columns exist
    required_columns = ["processed_text", "department"]
    missing_columns = [col for col in required_columns if col not in train_df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {list(train_df.columns)}"
        )

    print(f"Train set: {len(train_df):,} records")
    print(f"Test set: {len(test_df):,} records")

    # Check department distribution
    print(f"\nDepartment distribution:")
    print(train_df["department"].value_counts())

    # Validate we have the expected departments
    unique_depts = train_df["department"].unique()
    expected_depts = {"Medical", "Road", "Sanitation", "Fire", "Electricity"}
    unexpected_depts = set(unique_depts) - expected_depts

    if unexpected_depts:
        print(f"\nWARNING: Found unexpected departments: {unexpected_depts}")

    print(f"\nFound {len(unique_depts)} department classes: {sorted(unique_depts)}")

    return train_df, test_df


def build_pipeline() -> Pipeline:
    """
    Build ML pipeline for department classification.

    Pipeline:
    1. TF-IDF Vectorization (text → numerical features)
    2. LinearSVC (fast, accurate for text classification)
    """
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,  # Top 5000 most important words
                    ngram_range=(1, 2),  # Unigrams and bigrams
                    min_df=2,  # Ignore rare words (< 2 occurrences)
                    max_df=0.95,  # Ignore very common words (> 95%)
                    sublinear_tf=True,  # Apply sublinear tf scaling
                ),
            ),
            (
                "classifier",
                LinearSVC(
                    C=1.0,  # Regularization strength
                    max_iter=2000,  # Maximum iterations
                    random_state=42,
                ),
            ),
        ]
    )

    return pipeline


def train_model(
    train_df: pd.DataFrame, use_grid_search: bool = False
) -> Pipeline:
    """
    Train the department classifier.

    Args:
        train_df: Training DataFrame
        use_grid_search: Whether to perform hyperparameter tuning

    Returns:
        Trained pipeline
    """
    X_train = train_df["processed_text"]
    y_train = train_df["department"]

    print("\n" + "=" * 60)
    print("Training Department Classifier")
    print("=" * 60)

    if use_grid_search:
        print("Performing hyperparameter tuning with GridSearchCV...")

        # Parameter grid for tuning
        param_grid = {
            "tfidf__max_features": [3000, 5000, 10000],
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "classifier__C": [0.1, 1.0, 10.0],
        }

        pipeline = build_pipeline()
        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, n_jobs=-1, verbose=2, scoring="accuracy"
        )

        grid_search.fit(X_train, y_train)

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

        return grid_search.best_estimator_

    else:
        print("Training with default parameters...")
        pipeline = build_pipeline()

        # Cross-validation
        print("Performing 5-fold cross-validation...")
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=5, n_jobs=-1, verbose=1
        )
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Train on full training set
        print("Training on full training set...")
        pipeline.fit(X_train, y_train)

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
    y_test = test_df["department"]

    print("\n" + "=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    # Make predictions
    y_pred = pipeline.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    departments = sorted(test_df["department"].unique())
    cm_df = pd.DataFrame(cm, index=departments, columns=departments)
    print(cm_df)

    # Return metrics as dictionary
    return {
        "accuracy": accuracy,
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": cm.tolist(),
        "department_labels": departments,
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
    model_path = MODEL_DIR / "department_classifier.pkl"
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved to: {model_path}")

    # Save metadata
    metadata = {
        "model_type": "department_classifier",
        "algorithm": "TF-IDF + LinearSVC",
        "accuracy": metrics["accuracy"],
        "weighted_f1": metrics["classification_report"]["weighted avg"]["f1-score"],
        "department_labels": metrics["department_labels"],
        "trained_date": pd.Timestamp.now().isoformat(),
    }

    metadata_path = MODEL_DIR / "department_classifier_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to: {metadata_path}")


def main(use_grid_search: bool = False):
    """Main training function."""
    print("=" * 60)
    print("Department Classifier Training Script")
    print("=" * 60)

    # Load data
    train_df, test_df = load_data()

    # Train model
    pipeline = train_model(train_df, use_grid_search=use_grid_search)

    # Evaluate
    metrics = evaluate_model(pipeline, test_df)

    # Save
    save_model(pipeline, metrics)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final Test Accuracy: {metrics['accuracy']:.4f}")
    print(
        f"Weighted F1-Score: {metrics['classification_report']['weighted avg']['f1-score']:.4f}"
    )


if __name__ == "__main__":
    # Set use_grid_search=True for hyperparameter tuning (slower)
    main(use_grid_search=False)
