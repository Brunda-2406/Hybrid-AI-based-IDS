"""
Feature engineering for the cloud-log anomaly detector (Phase 2b).

Two categories of features:
  1. Raw event features (one-hot categoricals + numeric fields + time)
  2. User-relative features — how unusual is THIS event for THIS specific
     user, not for the population. This directly targets the insider-
     threat framing already built into generate_cloud_logs.py (anomalies
     are deviations from a user's own profile, not population outliers).
     Without these, a plain autoencoder risks missing insider patterns
     that aren't extreme in absolute terms but are extreme for that
     particular user.

User baselines are computed ONLY from each user's training-period NORMAL
events — never from test-period data, and never from anomalous events —
to avoid leaking information the detector shouldn't have access to.
"""
import numpy as np
import pandas as pd

from cloud_log_schema import EventType, OUTCOMES, REGIONS, ROLES

CATEGORICAL_COLUMNS = ["event_type", "source_region", "outcome", "role"]
NUMERIC_COLUMNS = ["bytes_transferred", "resource_count", "instance_count"]

# Fixed, exhaustive category value spaces per column — NOT derived from
# whatever happens to appear in a given data sample. This matters a lot
# for "outcome" specifically: normal events only ever have outcome=
# "success" (only anomalous logins produce "failure"), so if fit from
# normal-only training data, "failure" would never become a feature
# column at all — silently dropping the clearest signal for detecting
# credential-compromise anomalies before the model ever sees it.
KNOWN_CATEGORY_VALUES = {
    "event_type": [e.value for e in EventType],
    "source_region": REGIONS,
    "outcome": OUTCOMES,
    "role": ROLES,
}


def build_user_baselines(train_normal_df: pd.DataFrame) -> pd.DataFrame:
    """Compute each user's typical behavior from TRAINING-period NORMAL
    events only. Returns a DataFrame indexed by user_id."""
    agg = train_normal_df.groupby("user_id").agg(
        baseline_mean_bytes=("bytes_transferred", lambda s: s.mean() if s.notna().any() else 0.0),
        baseline_mean_instances=("instance_count", lambda s: s.mean() if s.notna().any() else 0.0),
        baseline_typical_hour=("timestamp", lambda s: s.dt.hour.median()),
    )
    # Most frequent source_region per user, as their "home" region for
    # this purpose (independent of the true home_region used internally
    # by the generator — the detector shouldn't have access to that).
    home_region = train_normal_df.groupby("user_id")["source_region"].agg(lambda s: s.mode().iloc[0])
    agg["baseline_home_region"] = home_region

    # Global fallback for any user with no training-period normal events
    # (shouldn't happen with this generator, but defensive nonetheless).
    agg = agg.fillna({
        "baseline_mean_bytes": train_normal_df["bytes_transferred"].mean(),
        "baseline_mean_instances": train_normal_df["instance_count"].mean(),
        "baseline_typical_hour": train_normal_df["timestamp"].dt.hour.median(),
    })
    return agg


def add_user_relative_features(df: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """Add features measuring deviation from each event's user's own
    baseline. Ratios are used (not raw differences) so scale differences
    between low-activity and high-activity users don't dominate."""
    df = df.merge(baselines, left_on="user_id", right_index=True, how="left")

    # Fallback for any user not seen in training baselines (e.g. if the
    # user population differs between train/test periods).
    global_bytes = baselines["baseline_mean_bytes"].mean()
    global_instances = baselines["baseline_mean_instances"].mean()
    global_hour = baselines["baseline_typical_hour"].mean()
    df["baseline_mean_bytes"] = df["baseline_mean_bytes"].fillna(global_bytes)
    df["baseline_mean_instances"] = df["baseline_mean_instances"].fillna(global_instances)
    df["baseline_typical_hour"] = df["baseline_typical_hour"].fillna(global_hour)

    df["bytes_ratio_to_baseline"] = (
        df["bytes_transferred"].fillna(0) / df["baseline_mean_bytes"].replace(0, 1)
    ).clip(upper=100)  # cap extreme ratios so a single outlier doesn't dominate scaling

    df["instances_ratio_to_baseline"] = (
        df["instance_count"].fillna(0) / df["baseline_mean_instances"].replace(0, 1)
    ).clip(upper=100)

    event_hour = df["timestamp"].dt.hour
    hour_diff = (event_hour - df["baseline_typical_hour"]).abs()
    df["hour_deviation"] = np.minimum(hour_diff, 24 - hour_diff)  # circular distance (23:00 vs 01:00 is close, not far)

    df["is_foreign_region"] = (df["source_region"] != df["baseline_home_region"]).astype(int)

    return df


class FeatureEncoder:
    """Fits one-hot category mappings on TRAINING data, applies them
    consistently to any other data (test set, future batches) — new
    unseen categories at inference time map to all-zero columns rather
    than crashing or silently creating a new column."""

    def __init__(self):
        self.category_values = {}
        self.feature_columns = None

    def fit(self, df: pd.DataFrame):
        # Deliberately ignores df's actual category values — uses the
        # fixed schema-defined space instead. See KNOWN_CATEGORY_VALUES
        # comment for why (e.g. "failure" outcome would otherwise vanish).
        self.category_values = KNOWN_CATEGORY_VALUES
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        pieces = []

        for col in CATEGORICAL_COLUMNS:
            for val in self.category_values[col]:
                pieces.append((f"{col}_{val}", (df[col] == val).astype(int)))

        numeric_engineered = [
            "bytes_ratio_to_baseline",
            "instances_ratio_to_baseline",
            "hour_deviation",
            "is_foreign_region",
        ]
        for col in numeric_engineered:
            pieces.append((col, df[col].astype(float)))

        result = pd.DataFrame({name: values for name, values in pieces}, index=df.index)

        if self.feature_columns is None:
            self.feature_columns = result.columns.tolist()
        else:
            # Ensure identical column set/order across calls (important
            # for a neural net — column order must match training).
            result = result.reindex(columns=self.feature_columns, fill_value=0)

        return result


def build_features(df: pd.DataFrame, baselines: pd.DataFrame, encoder: FeatureEncoder = None, fit_encoder: bool = False):
    """End-to-end: add user-relative features, then one-hot encode.
    Pass fit_encoder=True only for the training set."""
    df = add_user_relative_features(df, baselines)

    if fit_encoder:
        encoder = FeatureEncoder().fit(df)

    features = encoder.transform(df)
    return features, encoder
