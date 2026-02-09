"""
Download NYC 311 Service Requests dataset for training ML models.

This script fetches civic issue data from NYC Open Data (Socrata API)
and saves it for preprocessing and model training.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from sodapy import Socrata

# NYC Open Data configuration
DATASET_ID = "erm2-nwe9"  # 311 Service Requests from 2010 to Present
DOMAIN = "data.cityofnewyork.us"
APP_TOKEN = os.getenv("SOCRATA_APP_TOKEN")  # Optional: improves rate limits

# Dataset configuration
SAMPLE_SIZE = 500000  # Number of records to download
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "nyc_311.csv"

# Relevant fields to fetch
FIELDS_TO_FETCH = [
    "unique_key",
    "created_date",
    "closed_date",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_address",
    "city",
    "status",
    "resolution_description",
    "borough",
]


def download_nyc_311_data(limit: int = SAMPLE_SIZE) -> pd.DataFrame:
    """
    Download NYC 311 service request data via Socrata API.

    Args:
        limit: Number of records to fetch (default: 500,000)

    Returns:
        DataFrame with NYC 311 service requests
    """
    print(f"Connecting to NYC Open Data API (domain: {DOMAIN})...")

    # Initialize Socrata client (no authentication required for public data)
    client = Socrata(DOMAIN, APP_TOKEN, timeout=30)

    try:
        # Fetch records with pagination
        print(f"Fetching {limit:,} records from dataset {DATASET_ID}...")
        print("This may take several minutes...")

        # Filter for recent records with descriptions
        # SoQL query: only records with complaint_type and descriptor
        results = client.get(
            DATASET_ID,
            select=",".join(FIELDS_TO_FETCH),
            where="complaint_type IS NOT NULL AND descriptor IS NOT NULL",
            order="created_date DESC",
            limit=limit,
        )

        print(f"Downloaded {len(results):,} records")

        # Convert to DataFrame
        df = pd.DataFrame.from_records(results)

        return df

    finally:
        client.close()


def preprocess_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic preprocessing of raw NYC 311 data.

    Args:
        df: Raw DataFrame from Socrata API

    Returns:
        Preprocessed DataFrame
    """
    print("Preprocessing data...")

    # Create combined text field for ML training
    df["combined_text"] = (
        df["complaint_type"].fillna("")
        + " "
        + df["descriptor"].fillna("")
        + " "
        + df["location_type"].fillna("")
        + " "
        + df["incident_address"].fillna("")
    )

    # Convert dates
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["closed_date"] = pd.to_datetime(df["closed_date"], errors="coerce")

    # Calculate response time (for severity scoring)
    df["response_time_hours"] = (
        (df["closed_date"] - df["created_date"]).dt.total_seconds() / 3600
    )

    # Remove records without essential fields
    df = df.dropna(subset=["complaint_type", "combined_text"])

    print(f"After preprocessing: {len(df):,} records")

    return df


def save_dataset(df: pd.DataFrame, output_path: Path) -> None:
    """
    Save dataset to CSV file.

    Args:
        df: DataFrame to save
        output_path: Path to output CSV file
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


def main():
    """Main execution function."""
    print("=" * 60)
    print("NYC 311 Dataset Download Script")
    print("=" * 60)

    # Check if file already exists
    if OUTPUT_FILE.exists():
        print(f"\nDataset already exists at: {OUTPUT_FILE}")
        response = input("Do you want to re-download? (y/N): ").lower()
        if response != "y":
            print("Skipping download.")
            return

    # Download data
    df = download_nyc_311_data(limit=SAMPLE_SIZE)

    # Preprocess
    df = preprocess_raw_data(df)

    # Save
    save_dataset(df, OUTPUT_FILE)

    # Print summary statistics
    print("\n" + "=" * 60)
    print("Dataset Summary")
    print("=" * 60)
    print(f"Total records: {len(df):,}")
    print(f"\nTop 10 complaint types:")
    print(df["complaint_type"].value_counts().head(10))
    print(f"\nDate range: {df['created_date'].min()} to {df['created_date'].max()}")
    print("\nDataset ready for preprocessing and model training!")


if __name__ == "__main__":
    main()
