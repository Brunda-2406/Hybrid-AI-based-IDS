"""
Resampling for severely imbalanced multi-class CIC-IDS2017 data.

Handles the specific problem this dataset has: one huge majority (BENIGN,
~2.1M), a few large-ish minorities (DoS, DDoS, PortScan), and several tiny
ones (Web Attack, Botnet, and especially Infiltration at only ~36 total
samples). Plain SMOTE with default settings breaks on classes this small
and naively balancing every class to match the majority would mean
generating close to 2 million synthetic Infiltration samples from ~29 real
ones in a training fold — not realistic augmentation, just manufactured
noise. This module caps oversampling at a sane multiple of each class's
real sample count instead.

PERFORMANCE NOTE: SMOTETomek/SMOTEENN's cleaning step (Tomek links / ENN)
needs nearest-neighbor search across every row it's given. With a ~2M-row
training fold across 78 features, that search degrades toward near-brute-
force (measured directly: time scales close to quadratically, roughly
8.3e-9 * n^2 seconds), making cleaning alone potentially take hours. To
keep this tractable, large classes are undersampled down to `majority_cap`
BEFORE oversampling/cleaning — this cuts row count feeding into the
expensive step by roughly 10x on this dataset's fold sizes. Measured:
majority_cap=30,000 -> ~1.9 min/fold on a real ~2M-row fold.

EVIDENCE-DRIVEN REFINEMENT (Phase 2a before/after comparison): oversampling
Botnet specifically made precision WORSE (RF: 0.361 -> 0.273, XGBoost:
0.584 -> 0.440) for ~zero recall benefit (Botnet recall was already ~0.99
without any oversampling at all). Infiltration, by contrast, genuinely
benefited from oversampling on both recall and precision. See
docs/phase2a_results_log.md for the full comparison. NO_OVERSAMPLE_CLASSES
in config.py encodes this — classes listed there get majority-capped like
everything else, but are excluded from SMOTE's oversampling step.

IMPORTANT: call this only on a training fold, never on the full dataset
before a train/test or CV split — resampling before splitting lets
synthetic points leak information about validation-fold samples into
training. See docs/phase2a_task_brief.md, decision #3.
"""
from collections import Counter

from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

RANDOM_SEED = 42


def _build_undersampling_strategy(y_train, majority_cap: int) -> dict:
    """Any class with more samples than majority_cap gets capped down to
    majority_cap. Runs BEFORE oversampling/cleaning specifically to keep
    the Tomek/ENN nearest-neighbor search tractable."""
    counts = Counter(y_train)
    return {cls: majority_cap for cls, count in counts.items() if count > majority_cap}


def _build_sampling_strategy(
    y_train,
    target_count: int,
    max_oversample_multiplier: int,
    exclude_from_oversampling: list = None,
) -> tuple:
    """Decide a per-class target sample count for oversampling.

    Each minority class is oversampled toward `target_count`, but capped
    at `max_oversample_multiplier` times its original size, and never
    beyond the majority class size. Classes with fewer than 2 real
    samples can't be resampled by SMOTE at all and are skipped, not
    crashed on. Classes in `exclude_from_oversampling` are deliberately
    left untouched even if they'd otherwise qualify — see module
    docstring for why Botnet is excluded by default via config.py.
    """
    exclude_from_oversampling = exclude_from_oversampling or []
    counts = Counter(y_train)
    majority_class = max(counts, key=counts.get)
    majority_count = counts[majority_class]

    sampling_strategy = {}
    skipped = []
    excluded = []

    for cls, count in counts.items():
        if cls == majority_class:
            continue
        if cls in exclude_from_oversampling:
            excluded.append((cls, count))
            continue
        if count < 2:
            skipped.append((cls, count))
            continue
        target = min(target_count, count * max_oversample_multiplier, majority_count)
        target = max(target, count)
        sampling_strategy[cls] = int(target)

    return sampling_strategy, skipped, excluded


def _safe_k_neighbors(y_train, sampling_strategy: dict, max_k: int = 5) -> int:
    counts = Counter(y_train)
    smallest_class_count = min(counts[cls] for cls in sampling_strategy)
    return max(1, min(max_k, smallest_class_count - 1))


def apply_resampling(
    X_train,
    y_train,
    method: str = "smotetomek",
    target_count: int = 5000,
    max_oversample_multiplier: int = 20,
    majority_cap: int = 30_000,
    oversample: bool = True,
    exclude_from_oversampling: list = None,
    random_state: int = RANDOM_SEED,
):
    """Resample a training fold to address severe class imbalance.

    Args:
        X_train, y_train: training data for ONE fold only (see module
            docstring — never call this before a train/test split).
        method: "smotetomek" or "smoteenn". Ignored if oversample=False.
        target_count: sample count minority classes are oversampled
            towards, subject to the multiplier cap below.
        max_oversample_multiplier: a class is never oversampled beyond
            this multiple of its original size, regardless of
            target_count — prevents flooding tiny classes with mostly-
            synthetic near-duplicate data.
        majority_cap: any class larger than this gets undersampled down
            to this size BEFORE oversampling/cleaning — keeps the
            expensive nearest-neighbor cleaning step tractable. Measured
            at ~1.9 min/fold for a real ~2M-row fold with cap=30,000.
        oversample: if False, skip SMOTE/Tomek/ENN entirely and return
            only the majority-undersampled data — used for building a
            CONTROLLED before/after comparison (same majority cap in
            both conditions, oversampling toggled).
        exclude_from_oversampling: list of encoded class labels to skip
            oversampling for even if they'd otherwise qualify. These
            classes still get majority-capped (if applicable) but SMOTE
            leaves their real sample count untouched. Pass
            config.NO_OVERSAMPLE_CLASSES for the evidence-based default
            (excludes Botnet — see module docstring).
        random_state: for reproducibility.

    Returns:
        (X_resampled, y_resampled).
    """
    if method not in ("smotetomek", "smoteenn"):
        raise ValueError(f"method must be 'smotetomek' or 'smoteenn', got {method!r}")

    print("--- Class counts before resampling ---")
    original_counts = Counter(y_train)
    for cls, count in sorted(original_counts.items()):
        print(f"  {cls}: {count:,}")

    undersample_strategy = _build_undersampling_strategy(y_train, majority_cap)
    if undersample_strategy:
        print(f"\n--- Undersampling large classes to {majority_cap:,} (keeps Tomek/ENN tractable) ---")
        for cls, cap in undersample_strategy.items():
            print(f"  class {cls}: {original_counts[cls]:,} -> {cap:,}")
        rus = RandomUnderSampler(sampling_strategy=undersample_strategy, random_state=random_state)
        X_train, y_train = rus.fit_resample(X_train, y_train)

    before_counts = Counter(y_train)

    if not oversample:
        print("\noversample=False — returning majority-undersampled data without SMOTE (used for controlled before/after comparisons).")
        return X_train, y_train

    sampling_strategy, skipped, excluded = _build_sampling_strategy(
        y_train, target_count, max_oversample_multiplier, exclude_from_oversampling
    )

    if excluded:
        print(f"\nExcluded from oversampling (evidence-based, see config.NO_OVERSAMPLE_CLASSES): {excluded}")
    if skipped:
        print(f"\nWARNING: classes with fewer than 2 samples cannot be resampled and are left as-is: {skipped}")

    if not sampling_strategy:
        print("\nNo classes eligible for oversampling in this fold — returning data as-is (after undersampling, if any).")
        return X_train, y_train

    k_neighbors = _safe_k_neighbors(y_train, sampling_strategy)
    print(f"\nUsing k_neighbors={k_neighbors} (auto-reduced for smallest eligible class)")
    print(f"Target counts: {sampling_strategy}")

    approx_input_rows = len(y_train)
    est_seconds = 8.3e-9 * (approx_input_rows ** 2)
    print(f"Estimated cleaning time for ~{approx_input_rows:,} rows: ~{est_seconds / 60:.1f} min (rough estimate)")

    smote = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=random_state)

    if method == "smotetomek":
        resampler = SMOTETomek(smote=smote, random_state=random_state)
    else:
        resampler = SMOTEENN(smote=smote, random_state=random_state)

    try:
        X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
    except ValueError as e:
        print(f"\nResampling failed even after safety adjustments ({e}). Falling back to plain SMOTE (no Tomek/ENN cleanup).")
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print("\n--- Class counts after resampling ---")
    after_counts = Counter(y_resampled)
    for cls, count in sorted(after_counts.items()):
        before = before_counts.get(cls, 0)
        print(f"  {cls}: {count:,} (was {before:,})")

    return X_resampled, y_resampled


if __name__ == "__main__":
    import time
    import numpy as np

    rng = np.random.RandomState(RANDOM_SEED)
    n_features = 78

    class_sizes = {
        0: 1_676_045, 4: 155_005, 3: 102_411, 6: 72_555,
        2: 7_320, 7: 1_714, 1: 1_559, 5: 29,
    }

    X_parts, y_parts = [], []
    for cls, size in class_sizes.items():
        X_parts.append(rng.normal(loc=cls * 0.01, scale=1.0, size=(size, n_features)).astype(np.float32))
        y_parts.append(np.full(size, cls))
    X_test = np.vstack(X_parts)
    y_test = np.concatenate(y_parts)

    print("=" * 60)
    print(f"SELF-TEST: apply_resampling with Botnet (class 1) excluded from oversampling")
    print("=" * 60)

    start = time.time()
    X_res, y_res = apply_resampling(X_test, y_test, method="smotetomek", exclude_from_oversampling=[1])
    elapsed = time.time() - start

    print(f"\nFinal resampled shape: {X_res.shape}")
    print(f"Total time: {elapsed:.1f}s")
    print("Self-test passed — no exceptions raised.")
