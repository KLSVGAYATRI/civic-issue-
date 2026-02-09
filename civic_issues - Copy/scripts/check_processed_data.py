"""
Diagnostic script to check processed training data.

Run this to verify your processed data has the correct structure
before training models.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"


def check_data():
    """Check processed training data for common issues."""
    print("=" * 60)
    print("Data Diagnostic Tool")
    print("=" * 60)

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    # Check if files exist
    if not train_path.exists():
        print(f"❌ Training data not found at: {train_path}")
        print("   Please run preprocessing first.")
        return

    if not test_path.exists():
        print(f"❌ Test data not found at: {test_path}")
        print("   Please run preprocessing first.")
        return

    print(f"✅ Found training data: {train_path}")
    print(f"✅ Found test data: {test_path}")

    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"  Train set: {len(train_df):,} records")
    print(f"  Test set: {len(test_df):,} records")

    # Check columns
    print("\n" + "=" * 60)
    print("Column Check")
    print("=" * 60)

    print(f"\nAvailable columns ({len(train_df.columns)}):")
    for col in train_df.columns:
        print(f"  - {col}")

    # Check required columns for each model
    required_cols = {
        "department": "Department Classifier",
        "processed_text": "All Models",
        "severity_score": "Severity Regressor",
        "is_sensitive": "Sensitivity Detector",
    }

    print("\n" + "=" * 60)
    print("Required Columns Check")
    print("=" * 60)

    for col, model in required_cols.items():
        if col in train_df.columns:
            print(f"✅ {col:<20} (for {model})")
        else:
            print(f"❌ {col:<20} MISSING (needed for {model})")

    # Check department labels
    print("\n" + "=" * 60)
    print("Department Classifier Labels")
    print("=" * 60)

    if "department" in train_df.columns:
        print("\nDepartment distribution:")
        dept_counts = train_df["department"].value_counts()
        print(dept_counts)

        unique_depts = train_df["department"].unique()
        print(f"\nUnique departments ({len(unique_depts)}):")
        for dept in sorted(unique_depts):
            print(f"  - {dept}")

        expected_depts = {"Medical", "Road", "Sanitation", "Fire", "Electricity"}
        unexpected = set(unique_depts) - expected_depts
        if unexpected:
            print(f"\n⚠️  WARNING: Found unexpected departments: {unexpected}")
        else:
            print("\n✅ All departments are valid")
    else:
        print("❌ 'department' column not found")

    # Check severity scores
    print("\n" + "=" * 60)
    print("Severity Regressor Labels")
    print("=" * 60)

    if "severity_score" in train_df.columns:
        print("\nSeverity score statistics:")
        print(train_df["severity_score"].describe())

        if train_df["severity_score"].min() < 0 or train_df["severity_score"].max() > 1:
            print(
                "\n⚠️  WARNING: Severity scores outside valid range [0.0, 1.0]"
            )
        else:
            print("\n✅ Severity scores in valid range [0.0, 1.0]")
    else:
        print("❌ 'severity_score' column not found")

    # Check sensitivity labels
    print("\n" + "=" * 60)
    print("Sensitivity Detector Labels")
    print("=" * 60)

    if "is_sensitive" in train_df.columns:
        print("\nSensitivity distribution:")
        sens_counts = train_df["is_sensitive"].value_counts()
        print(sens_counts)

        unique_sens = train_df["is_sensitive"].unique()
        print(f"\nUnique values in 'is_sensitive': {sorted(unique_sens)}")

        # Check if it's binary
        if len(unique_sens) != 2:
            print(
                f"\n⚠️  WARNING: Expected 2 classes (binary), found {len(unique_sens)}"
            )
            print(f"   Values: {unique_sens}")
            print(
                "   'is_sensitive' should only contain True/False or 0/1"
            )
        else:
            print("\n✅ Binary classification (2 classes)")

        # Check class imbalance
        if len(sens_counts) == 2:
            ratio = sens_counts.min() / sens_counts.max()
            if ratio < 0.1:
                print(
                    f"\n⚠️  WARNING: Severe class imbalance (ratio: {ratio:.3f})"
                )
                print("   Consider using SMOTE: main(use_smote=True)")
            else:
                print(f"\n✅ Class balance acceptable (ratio: {ratio:.3f})")
    else:
        print("❌ 'is_sensitive' column not found")

    # Check processed text
    print("\n" + "=" * 60)
    print("Text Data Check")
    print("=" * 60)

    if "processed_text" in train_df.columns:
        # Check for empty text
        empty_count = (train_df["processed_text"].str.len() == 0).sum()
        if empty_count > 0:
            print(
                f"\n⚠️  WARNING: {empty_count} records have empty processed_text"
            )
        else:
            print("\n✅ No empty text records")

        # Sample text
        print("\nSample processed text (first 3 records):")
        for i, text in enumerate(train_df["processed_text"].head(3)):
            print(f"  {i+1}. {text[:100]}...")
    else:
        print("❌ 'processed_text' column not found")

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    all_required = [
        "department" in train_df.columns,
        "processed_text" in train_df.columns,
        "severity_score" in train_df.columns,
        "is_sensitive" in train_df.columns,
    ]

    if all(all_required):
        print("\n✅ Data looks good! You can proceed with model training.")
        print("\nNext steps:")
        print("  1. python app/ml/training/train_department.py")
        print("  2. python app/ml/training/train_severity.py")
        print("  3. python app/ml/training/train_sensitivity.py")
    else:
        print("\n❌ Data has issues. Please re-run preprocessing.")
        print("\nRun preprocessing with:")
        print("  python -c \"")
        print("import pandas as pd")
        print("from app.ml.training.utils import create_training_dataset, split_train_test, save_processed_data")
        print("raw_df = pd.read_csv('data/raw/nyc_311.csv')")
        print("df = create_training_dataset(raw_df)")
        print("train_df, test_df = split_train_test(df)")
        print("save_processed_data(train_df, test_df, 'data/processed')")
        print('  "')


if __name__ == "__main__":
    check_data()
