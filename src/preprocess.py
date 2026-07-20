"""
Clean raw CIC-IDS2017 data into an ML-ready dataset.
Run standalone: python src/preprocess.py

Pipeline: load -> strip columns -> drop leaky/id columns -> handle
inf/NaN -> encode labels -> save to parquet.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import PROCESSED_FILE, TARGET_COLUMN
from load_data import load_raw_csvs

# Columns that either identify a specific flow (and would leak into a
# trained model, quietly inflating accuracy) or add nothing useful.
# IMPORTANT: check this list against your own dataset's column names —
# CIC-IDS2017 CSV exports vary slightly in naming between subsets.
LEAKY_OR_USELESS_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Timestamp",
    "source_file",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop identifier / leaky columns if present
    cols_to_drop = [c for c in LEAKY_OR_USELESS_COLUMNS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped columns: {cols_to_drop}")

    # Replace inf with NaN, then drop rows with any NaN in numeric cols
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna()
    print(f"Dropped {before - len(df):,} rows with NaN/inf values")

    # Drop exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df):,} duplicate rows")

    return df


def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """Encode the label column. Kept separate from `clean` so you can
    swap in multi-class labels later (Phase 2) without touching cleaning
    logic."""
    le = LabelEncoder()
    df[TARGET_COLUMN] = le.fit_transform(df[TARGET_COLUMN])
    print("\nLabel encoding:")
    for i, cls in enumerate(le.classes_):
        print(f"  {i} -> {cls}")
    return df, le


def run():
    df = load_raw_csvs()
    df = clean(df)
    df, label_encoder = encode_labels(df)

    df.to_parquet(PROCESSED_FILE, index=False)
    print(f"\nSaved processed dataset to {PROCESSED_FILE}")
    print(f"Final shape: {df.shape}")

    return df, label_encoder


if __name__ == "__main__":
    run()
