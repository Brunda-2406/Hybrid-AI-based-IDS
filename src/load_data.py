"""
Load raw CIC-IDS2017 CSVs and run a quick sanity check.
Run standalone: python src/load_data.py
"""
import pandas as pd
from config import RAW_DATA_DIR, RAW_FILES, TARGET_COLUMN


def check_column_consistency(frames: dict) -> None:
    """Compare column sets across all loaded files and report differences.

    pd.concat silently fills missing columns with NaN when column sets
    don't match across files — which would show up downstream as
    unexplained "missing values" with no obvious cause. Checking
    explicitly here catches that before it's mistaken for a data quality
    issue elsewhere in the pipeline.
    """
    all_columns = {fname: set(df.columns) for fname, df in frames.items()}
    reference_file, reference_cols = next(iter(all_columns.items()))

    mismatches_found = False
    for fname, cols in all_columns.items():
        if cols != reference_cols:
            mismatches_found = True
            missing = reference_cols - cols
            extra = cols - reference_cols
            print(f"  Column mismatch in {fname} (vs {reference_file}):")
            if missing:
                print(f"    Missing: {sorted(missing)}")
            if extra:
                print(f"    Extra: {sorted(extra)}")

    if not mismatches_found:
        print(f"  All {len(frames)} files have identical column sets ({len(reference_cols)} columns) — safe to concatenate.")
    else:
        print(
            "  WARNING: mismatched columns will be filled with NaN after "
            "concatenation, not dropped. Check whether this is expected "
            "(e.g. a genuinely different feature set for that day) before "
            "proceeding — otherwise these NaNs get silently removed in "
            "the dropna() cleaning step and you lose more rows than "
            "expected without knowing why."
        )


def load_raw_csvs(filenames=None) -> pd.DataFrame:
    """Load one or more raw CIC-IDS2017 CSVs and concatenate them.

    CIC-IDS2017 files often have inconsistent encodings and stray
    whitespace in column names — handled here so downstream code
    doesn't have to think about it.
    """
    filenames = filenames or RAW_FILES
    frames = {}

    for fname in filenames:
        path = RAW_DATA_DIR / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Expected {path} — download it from the CIC-IDS2017 site "
                f"and place it in data/raw/ (see README.md)"
            )
        df = pd.read_csv(path, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()  # fixes " Label" -> "Label"
        frames[fname] = df
        print(f"Loaded {fname}: {df.shape[0]:,} rows, {df.shape[1]} columns")

    print("\n--- Column consistency check ---")
    check_column_consistency(frames)

    for fname, df in frames.items():
        df["source_file"] = fname

    combined = pd.concat(frames.values(), ignore_index=True)
    print(f"\nCombined dataset: {combined.shape[0]:,} rows, {combined.shape[1]} columns")
    return combined


def inspect(df: pd.DataFrame) -> None:
    """Print a quick health check of the loaded data."""
    print("\n--- Label distribution ---")
    print(df[TARGET_COLUMN].value_counts())

    print("\n--- Missing values (top 10 columns) ---")
    missing = df.isna().sum().sort_values(ascending=False)
    print(missing[missing > 0].head(10) if missing.any() else "None")

    print("\n--- Infinite values ---")
    numeric_df = df.select_dtypes(include="number")
    inf_count = (numeric_df == float("inf")).sum().sum() + (numeric_df == float("-inf")).sum().sum()
    print(f"{inf_count:,} infinite values found")

    print(f"\n--- Duplicate rows ---\n{df.duplicated().sum():,}")


if __name__ == "__main__":
    df = load_raw_csvs()
    inspect(df)
