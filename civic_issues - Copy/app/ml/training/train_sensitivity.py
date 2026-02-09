"""
Train sensitivity detection model.

This script trains a binary classifier to detect sensitive/confidential
content in civic issue descriptions.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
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
    required_columns = ["processed_text", "is_sensitive"]
    missing_columns = [col for col in required_columns if col not in train_df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {list(train_df.columns)}"
        )

    print(f"Train set: {len(train_df):,} records")
    print(f"Test set: {len(test_df):,} records")

    # Check class distribution
    print(f"\nTrain set sensitivity distribution:")
    print(train_df["is_sensitive"].value_counts())

    # Validate it's binary classification
    unique_classes = train_df["is_sensitive"].unique()
    if len(unique_classes) > 2:
        raise ValueError(
            f"Expected binary classification (2 classes), but found {len(unique_classes)} classes: {unique_classes}. "
            "Check if 'is_sensitive' column has correct boolean/binary values."
        )

    print(f"\nTest set sensitivity distribution:")
    print(test_df["is_sensitive"].value_counts())

    return train_df, test_df


def build_pipeline() -> Pipeline:
    """
    Build ML pipeline for sensitivity detection.

    Pipeline:
    1. TF-IDF Vectorization (text → numerical features)
    2. Logistic Regression with balanced class weights
    """
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=3000,
                    ngram_range=(1, 3),  # Include trigrams for phrases
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",  # Handle class imbalance
                    max_iter=1000,
                    random_state=42,
                    solver="lbfgs",  # Supports both binary and multiclass
                ),
            ),
        ]
    )

    return pipeline


def apply_smote(X_train, y_train):
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique) to balance classes.

    Args:
        X_train: Training features
        y_train: Training labels

    Returns:
        Resampled X_train, y_train
    """
    print("\nApplying SMOTE to balance classes...")

    # Check class distribution before SMOTE
    print(f"Before SMOTE: {pd.Series(y_train).value_counts().to_dict()}")

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"After SMOTE: {pd.Series(y_resampled).value_counts().to_dict()}")

    return X_resampled, y_resampled


def train_model(train_df: pd.DataFrame, use_smote: bool = False) -> Pipeline:
    """
    Train the sensitivity detection model.

    Args:
        train_df: Training DataFrame
        use_smote: Whether to apply SMOTE for class balancing

    Returns:
        Trained pipeline
    """
    X_train = train_df["processed_text"]
    y_train = train_df["is_sensitive"].astype(int)

    print("\n" + "=" * 60)
    print("Training Sensitivity Detection Model")
    print("=" * 60)

    pipeline = build_pipeline()

    if use_smote:
        # If using SMOTE, we need to fit TF-IDF first, then apply SMOTE
        print("Training with SMOTE...")

        # Fit TF-IDF
        tfidf = pipeline.named_steps["tfidf"]
        X_train_tfidf = tfidf.fit_transform(X_train)

        # Apply SMOTE
        X_train_balanced, y_train_balanced = apply_smote(
            X_train_tfidf.toarray(), y_train
        )

        # Train classifier on balanced data
        classifier = pipeline.named_steps["classifier"]
        classifier.fit(X_train_balanced, y_train_balanced)

    else:
        # Regular training with class_weight='balanced'
        print("Training with balanced class weights...")

        # Cross-validation
        print("Performing 5-fold cross-validation...")
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=5, scoring="f1", n_jobs=-1, verbose=1
        )
        print(f"Cross-validation F1 scores: {cv_scores}")
        print(f"Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Train on full training set
        print("Training on full training set...")
        pipeline.fit(X_train, y_train)

    # Train set performance
    train_pred = pipeline.predict(X_train)
    train_proba = pipeline.predict_proba(X_train)[:, 1]

    train_accuracy = accuracy_score(y_train, train_pred)
    train_auc = roc_auc_score(y_train, train_proba)

    print(f"\nTraining Set Performance:")
    print(f"  Accuracy: {train_accuracy:.4f}")
    print(f"  ROC-AUC: {train_auc:.4f}")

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
    y_test = test_df["is_sensitive"].astype(int)

    print("\n" + "=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    # Make predictions
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\nTest Set Performance:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Sensitive", "Sensitive"]))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Not Sensitive", "Actual Sensitive"],
        columns=["Predicted Not Sensitive", "Predicted Sensitive"],
    )
    print(cm_df)

    # Calculate precision-recall curve
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

    # Return metrics as dictionary
    report_dict = classification_report(
        y_test, y_pred, target_names=["Not Sensitive", "Sensitive"], output_dict=True
    )

    return {
        "accuracy": accuracy,
        "roc_auc": auc,
        "precision": report_dict["Sensitive"]["precision"],
        "recall": report_dict["Sensitive"]["recall"],
        "f1_score": report_dict["Sensitive"]["f1-score"],
        "confusion_matrix": cm.tolist(),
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
    model_path = MODEL_DIR / "sensitivity_detector.pkl"
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved to: {model_path}")

    # Save metadata
    metadata = {
        "model_type": "sensitivity_detector",
        "algorithm": "TF-IDF + LogisticRegression (balanced)",
        "accuracy": metrics["accuracy"],
        "roc_auc": metrics["roc_auc"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "trained_date": pd.Timestamp.now().isoformat(),
    }

    metadata_path = MODEL_DIR / "sensitivity_detector_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to: {metadata_path}")


def main(use_smote: bool = False):
    """Main training function."""
    print("=" * 60)
    print("Sensitivity Detection Model Training Script")
    print("=" * 60)

    # Load data
    train_df, test_df = load_data()

    # Train model
    pipeline = train_model(train_df, use_smote=use_smote)

    # Evaluate
    metrics = evaluate_model(pipeline, test_df)

    # Save
    save_model(pipeline, metrics)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final Test F1-Score: {metrics['f1_score']:.4f}")
    print(f"Final Test ROC-AUC: {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    # Set use_smote=True to apply SMOTE (if class imbalance is severe)
    main(use_smote=False)
