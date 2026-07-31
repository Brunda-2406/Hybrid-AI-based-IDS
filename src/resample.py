"""
Resampling for severely imbalanced multi-class CIC-IDS2017 data.

Handles the specific problem this dataset has: one huge majority (BENIGN,
~2.1M), a few large-ish minorities (DoS, DDoS, PortScan), and several tiny
ones (Web Attack, Botnet, and especially Infiltration at only ~36 total
samples). Plain SMOTE with default settings breaks on classes this small
(default k_neighbors=5 needs 6+ real samples to find neighbors from) and
naively balancing every class to match the majority would mean generating
close to 2 million synthetic Infiltration samples from ~29 real ones in a
training fold — that's not realistic data augmentation, it's manufacturing
near-duplicate noise. This module caps oversampling at a sane multiple of
each class's real sample count instead.

IMPORTANT: call this only on a training fold, never on the full dataset
before a train/test or CV split — resampling before splitting lets
synthetic points leak information about validation-fold samples into
training. See docs/phase2a_task_brief.md, decision #3.
"""
from collections import Counter

from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import SMOTE

RANDOM_SEED = 42


def _build_sampling_strategy(
    y_train, target_count: int, max_oversample_multiplier: int
) -> tuple[dict, list]:
    """Decide a per-class target sample count for oversampling.

    Each minority class is oversampled toward `target_count`, but capped
    at `max_oversample_multiplier` times its original size (so a class
    with 29 real samples and multiplier=20 tops out at 580 synthetic
    samples, not thousands) and never beyond the majority class size.
    Classes with fewer than 2 real samples can't be resampled by SMOTE at
    all (no pair to interpolate between) and are skipped, not crashed on.
    """
    counts = Counter(y_train)
    majority_class = max(counts, key=counts.get)
    majority_count = counts[majority_class]

    sampling_strategy = {}
    skipped = []

    for cls, count in counts.items():
        if cls == majority_class:
            continue
        if count < 2:
            skipped.append((cls, count))
            continue
        target = min(target_count, count * max_oversample_multiplier, majority_count)
        target = max(target, count)  # never request fewer than what already exists
        sampling_strategy[cls] = int(target)

    return sampling_strategy, skipped


def _safe_k_neighbors(y_train, sampling_strategy: dict, max_k: int = 5) -> int:
    """SMOTE's k_neighbors must be strictly less than the number of real
    samples in the smallest class being resampled — otherwise it can't
    find enough neighbors to interpolate from and raises a ValueError.
    This picks the largest safe value up to max_k."""
    counts = Counter(y_train)
    smallest_class_count = min(counts[cls] for cls in sampling_strategy)
    return max(1, min(max_k, smallest_class_count - 1))


def apply_resampling(
    X_train,
    y_train,
    method: str = "smotetomek",
    target_count: int = 5000,
    max_oversample_multiplier: int = 20,
    random_state: int = RANDOM_SEED,
):
    """Resample a training fold to address severe class imbalance.

    Args:
        X_train, y_train: training data for ONE fold only (see module
            docstring — never call this before a train/test split).
        method: "smotetomek" or "smoteenn". Both oversample minorities via
            SMOTE then clean up ambiguous majority-class points near the
            decision boundary (Tomek links or ENN respectively).
        target_count: the sample count minority classes are oversampled
            towards, subject to the multiplier cap below.
        max_oversample_multiplier: a class is never oversampled beyond
            this multiple of its original size, regardless of
            target_count — prevents flooding tiny classes (Infiltration)
            with mostly-synthetic near-duplicate data.
        random_state: for reproducibility.

    Returns:
        (X_resampled, y_resampled). If no classes are eligible for
        resampling (all minority classes have <2 samples), returns the
        original data unchanged with a warning printed.
    """
    if method not in ("smotetomek", "smoteenn"):
        raise ValueError(f"method must be 'smotetomek' or 'smoteenn', got {method!r}")

    print("--- Class counts before resampling ---")
    before_counts = Counter(y_train)
    for cls, count in sorted(before_counts.items()):
        print(f"  {cls}: {count:,}")

    sampling_strategy, skipped = _build_sampling_strategy(
        y_train, target_count, max_oversample_multiplier
    )

    if skipped:
        print(
            f"\nWARNING: classes with fewer than 2 samples in this fold "
            f"cannot be resampled by SMOTE and are left as-is: {skipped}"
        )

    if not sampling_strategy:
        print(
            "\nNo classes eligible for resampling in this fold — "
            "returning original data unchanged."
        )
        return X_train, y_train

    k_neighbors = _safe_k_neighbors(y_train, sampling_strategy)
    print(f"\nUsing k_neighbors={k_neighbors} (auto-reduced for smallest eligible class)")
    print(f"Target counts: {sampling_strategy}")

    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )

    if method == "smotetomek":
        resampler = SMOTETomek(smote=smote, random_state=random_state)
    else:
        resampler = SMOTEENN(smote=smote, random_state=random_state)

    try:
        X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
    except ValueError as e:
        print(
            f"\nResampling failed even after safety adjustments ({e}). "
            f"Falling back to plain SMOTE (no Tomek/ENN cleanup) with "
            f"the same sampling_strategy and k_neighbors."
        )
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print("\n--- Class counts after resampling ---")
    after_counts = Counter(y_resampled)
    for cls, count in sorted(after_counts.items()):
        before = before_counts.get(cls, 0)
        print(f"  {cls}: {count:,} (was {before:,})")

    return X_resampled, y_resampled


if __name__ == "__main__":
    # Quick self-test with synthetic data shaped like the real problem:
    # one huge majority, a few mid-size classes, and one Infiltration-like
    # class with a very small sample count. Not the real dataset — just
    # confirms the function runs end-to-end without crashing before
    # anyone plugs in the real multi-class parquet.
    import numpy as np

    rng = np.random.RandomState(RANDOM_SEED)
    n_features = 10

    class_sizes = {
        0: 20000,  # BENIGN-like majority
        1: 2000,   # DoS-like
        2: 800,    # PortScan-like
        3: 150,    # Web Attack-like
        4: 29,     # Infiltration-like (the hard case)
    }

    X_parts, y_parts = [], []
    for cls, size in class_sizes.items():
        X_parts.append(rng.normal(loc=cls, scale=1.0, size=(size, n_features)))
        y_parts.append(np.full(size, cls))

    X_test = np.vstack(X_parts)
    y_test = np.concatenate(y_parts)

    print("=" * 60)
    print("SELF-TEST: apply_resampling on synthetic imbalanced data")
    print("=" * 60)
    X_res, y_res = apply_resampling(X_test, y_test, method="smotetomek")
    print(f"\nFinal resampled shape: {X_res.shape}")
    print("Self-test passed — no exceptions raised.")
