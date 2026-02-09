"""
Data preprocessing utilities for civic issues ML training.

Functions for:
- Mapping NYC 311 complaint types to our department categories
- Calculating severity scores from response times
- Creating sensitivity labels
- Text preprocessing and feature engineering
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

# Mapping of NYC 311 complaint types to our department categories
DEPARTMENT_MAPPING = {
    "Medical": [
        "AMBULANCE",
        "EMS",
        "Emergency Medical Service",
        "Health",
        "Hospital",
        "Clinic",
        "Medical",
        "Injury",
        "Patient",
    ],
    "Road": [
        "Highway Condition",
        "Street Condition",
        "Traffic",
        "Traffic Signal Condition",
        "Pothole",
        "Bridge",
        "Pavement",
        "Road",
        "HIGHWAY",
        "STREET",
        "Roadway",
    ],
    "Sanitation": [
        "Sanitation Condition",
        "Dirty Conditions",
        "Garbage",
        "Trash",
        "Waste",
        "Sewer",
        "Dump",
        "Litter",
        "Cleaning",
        "SANIT",
    ],
    "Fire": [
        "Fire Safety",
        "Smoke",
        "Fire Alarm",
        "Burning",
        "Hazard",
        "Flame",
        "FIRE",
    ],
    "Electricity": [
        "Street Light Condition",
        "Electric",
        "Power",
        "Electrical",
        "Outage",
        "Blackout",
        "Transformer",
        "Wire",
    ],
}

# Keywords indicating sensitive content
SENSITIVE_KEYWORDS = [
    "attack",
    "stalking",
    "threat",
    "assault",
    "violence",
    "harassment",
    "harass",
    "abuse",
    "molest",
    "domestic",
    "family violence",
    "spouse",
    "extortion",
    "bribe",
    "confidential",
    "personal safety",
    "danger",
    "weapon",
]


def map_complaint_to_department(complaint_type: str) -> str | None:
    """
    Map NYC 311 complaint type to one of our department categories.

    Args:
        complaint_type: The complaint type from NYC 311 dataset

    Returns:
        Department name or None if no match
    """
    if pd.isna(complaint_type):
        return None

    complaint_lower = complaint_type.lower()

    for department, keywords in DEPARTMENT_MAPPING.items():
        for keyword in keywords:
            if keyword.lower() in complaint_lower:
                return department

    return None


def calculate_severity_score(
    response_time_hours: float | None,
    complaint_type: str,
    descriptor: str,
    status: str,
) -> float:
    """
    Calculate severity score from complaint attributes.

    Severity score ranges from 0.0 (low) to 1.0 (critical).

    Args:
        response_time_hours: Time to resolution in hours
        complaint_type: Type of complaint
        descriptor: Complaint descriptor
        status: Resolution status

    Returns:
        Severity score between 0.0 and 1.0
    """
    base_severity = 0.3

    # Response time factor (faster response indicates higher severity)
    if pd.notna(response_time_hours) and response_time_hours > 0:
        # Urgent: resolved in < 2 hours
        if response_time_hours < 2:
            base_severity += 0.4
        # High priority: resolved in < 24 hours
        elif response_time_hours < 24:
            base_severity += 0.3
        # Medium priority: resolved in < 72 hours
        elif response_time_hours < 72:
            base_severity += 0.2
        # Low priority: longer than 3 days
        else:
            base_severity += 0.1

    # Keyword-based severity boost
    text = f"{complaint_type} {descriptor}".lower()

    critical_keywords = [
        "emergency",
        "urgent",
        "critical",
        "danger",
        "hazard",
        "ambulance",
        "fire",
        "injury",
    ]
    high_keywords = ["broken", "leak", "damage", "blocked", "unsafe"]

    if any(kw in text for kw in critical_keywords):
        base_severity += 0.2
    elif any(kw in text for kw in high_keywords):
        base_severity += 0.1

    # Status-based adjustment
    if pd.notna(status):
        status_lower = status.lower()
        if "started" in status_lower or "in progress" in status_lower:
            base_severity += 0.05

    return min(1.0, base_severity)


def detect_sensitive_content(text: str) -> bool:
    """
    Detect if text contains sensitive content.

    Args:
        text: Combined text from complaint

    Returns:
        True if sensitive content detected, False otherwise
    """
    if pd.isna(text):
        return False

    text_lower = text.lower()

    for keyword in SENSITIVE_KEYWORDS:
        if keyword in text_lower:
            return True

    return False


def preprocess_text(text: str) -> str:
    """
    Preprocess text for ML model training.

    Args:
        text: Raw text input

    Returns:
        Cleaned text
    """
    if pd.isna(text):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove special characters but keep spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra whitespace
    text = " ".join(text.split())

    return text


def create_training_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create processed training dataset from raw NYC 311 data.

    Args:
        raw_df: Raw DataFrame from download script

    Returns:
        Processed DataFrame with labels and features
    """
    print("Creating training dataset...")

    # Create a copy to avoid modifying original
    df = raw_df.copy()

    # Map complaint types to departments
    df["department"] = df["complaint_type"].apply(map_complaint_to_department)

    # Remove records that don't map to any department
    df = df.dropna(subset=["department"])
    print(f"Records with valid department mapping: {len(df):,}")

    # Calculate severity scores
    df["severity_score"] = df.apply(
        lambda row: calculate_severity_score(
            row.get("response_time_hours"),
            row.get("complaint_type", ""),
            row.get("descriptor", ""),
            row.get("status", ""),
        ),
        axis=1,
    )

    # Detect sensitive content
    df["is_sensitive"] = df["combined_text"].apply(detect_sensitive_content)

    # Preprocess text
    df["processed_text"] = df["combined_text"].apply(preprocess_text)

    # Remove records without processed text
    df = df[df["processed_text"].str.len() > 0]

    # Calculate priority score (with sensitivity boost)
    df["priority_score"] = df["severity_score"] + df["is_sensitive"].astype(float) * 0.15
    df["priority_score"] = df["priority_score"].clip(0, 1)

    print(f"Final training dataset: {len(df):,} records")
    print(f"\nDepartment distribution:")
    print(df["department"].value_counts())
    print(f"\nSensitivity distribution:")
    print(df["is_sensitive"].value_counts())
    print(f"\nSeverity score statistics:")
    print(df["severity_score"].describe())

    return df


def split_train_test(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train and test sets with stratification.

    Args:
        df: Input DataFrame
        test_size: Proportion of test set
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, test_df)
    """
    from sklearn.model_selection import train_test_split

    # Stratify by department to ensure balanced split
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["department"]
    )

    print(f"\nTrain set: {len(train_df):,} records")
    print(f"Test set: {len(test_df):,} records")

    return train_df, test_df


def save_processed_data(
    train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str
) -> None:
    """
    Save processed training and test datasets.

    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        output_dir: Output directory path
    """
    import os
    from pathlib import Path

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_path = output_path / "train.csv"
    test_path = output_path / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\nSaved training data to: {train_path}")
    print(f"Saved test data to: {test_path}")
