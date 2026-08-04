# Phase 2a: Multi-Class Classification with Resampling — Results

## Overview

Phase 1 established that DDoS and PortScan traffic are highly separable
from BENIGN using flow-level features alone, achieving near-perfect
accuracy. Phase 2a extends this to a genuinely harder problem: classifying
network traffic into 8 categories — BENIGN, DDoS, PortScan, DoS, Brute
Force, Botnet, Web Attack, and Infiltration — drawn from all available
CIC-IDS2017 daily subsets, under a severe class imbalance (58,196x between
the largest and smallest class; Infiltration has only 36 total samples).

## Methodology

Classification used Random Forest and XGBoost, evaluated with **stratified
5-fold cross-validation** rather than a single train/test split — with
Infiltration reduced to roughly 7 samples per fold, a single split would
make its metrics too unstable to report meaningfully. Class imbalance was
addressed with SMOTETomek (synthetic minority oversampling combined with
Tomek-link boundary cleaning), applied **inside each training fold only**,
never before the cross-validation split, to prevent synthetic near-
duplicate samples from leaking information into validation data.

A computational constraint shaped the resampling design: Tomek-link
cleaning requires nearest-neighbor search across every row it processes,
and on this dataset's ~78 features that search scales close to
quadratically with row count (measured directly: time ≈ 8.3×10⁻⁹ × n²
seconds). Applied naively to a full ~2 million-row training fold, this
would take upwards of 9 hours. To keep this tractable, oversized classes
(BENIGN, DoS, DDoS, PortScan) were undersampled to 30,000 samples before
the oversampling/cleaning step — a value chosen by directly measuring
runtime at several candidate sizes rather than by trial and error, giving
a full 5-fold run of roughly 15 minutes while still leaving the majority
class far larger than any minority.

## Initial Results and a Diagnosed Weakness

The first full run showed strong performance across most categories, but
a clear precision problem in the Botnet class:

| Class | RF Precision | RF Recall | XGB Precision | XGB Recall |
|---|---|---|---|---|
| BENIGN | 1.000 | 0.995 | 1.000 | 0.998 |
| **Botnet** | **0.273** | 0.990 | **0.440** | 0.997 |
| Brute Force | 0.969 | 0.999 | 0.982 | 1.000 |
| DDoS | 0.999 | 0.999 | 0.998 | 1.000 |
| DoS | 0.987 | 0.999 | 0.995 | 1.000 |
| Infiltration | 0.560 | 0.779 | 0.544 | 0.943 |
| PortScan | 0.988 | 0.999 | 0.989 | 0.999 |
| Web Attack | 0.837 | 0.991 | 0.927 | 0.995 |

Both models caught almost every real Botnet instance (recall ~0.99) but
also produced large numbers of false Botnet alerts. Rather than accept
this as an inherent limitation, we diagnosed it directly: a confusion
matrix breakdown showed that **100% of Botnet's false positives came from
BENIGN traffic** — no other attack category contributed any false Botnet
predictions. Given BENIGN outnumbers Botnet by roughly 1,000:1, even a
very small BENIGN misclassification rate (~0.25%) produces more false
Botnet alerts than there are real Botnet instances to find — a base-rate
effect, not a modeling error.

## A Controlled Experiment to Test the Fix

To determine whether SMOTE oversampling was actually helping Botnet or
just adding noise, we ran a controlled before/after comparison: both
conditions applied the same majority undersampling, and only one applied
minority oversampling on top — isolating what oversampling itself
contributes, rather than conflating it with the undersampling step.

The comparison showed Botnet's recall was **already ~0.99 without any
oversampling at all**, while Infiltration's recall improved measurably
with oversampling (+0.104 for Random Forest, +0.054 for XGBoost). In
other words: oversampling was necessary for Infiltration, but
unnecessary — and actively harmful to precision — for Botnet.

**No class was flagged as high-variance** across the 5 folds (std/mean
recall ratio above 30%), including Infiltration despite its extremely
small sample count. This consistency across folds is itself evidence the
results reflect a real signal rather than the luck of a single split.

## Refinement and Final Results

Based on this evidence, Botnet was excluded from SMOTE's oversampling
step (it still receives the same majority-class undersampling as
everything else — only its minority oversampling was removed). The
result was a clean, targeted improvement:

| Metric | Before | After | Change |
|---|---|---|---|
| RF Botnet precision | 0.273 | 0.411 | **+0.138** |
| RF Botnet recall | 0.990 | 0.988 | −0.002 |
| XGB Botnet precision | 0.440 | 0.605 | **+0.165** |
| XGB Botnet recall | 0.997 | 0.994 | −0.003 |

Precision improved substantially in both models for a negligible recall
cost — exactly the intended trade-off. Every other class's metrics
remained within rounding distance of the original run, confirming the
change was targeted rather than disruptive. As an unplanned secondary
effect, Infiltration's precision also improved slightly (XGBoost:
0.544 → 0.638), plausibly because removing Botnet's synthetic samples
altered decision boundaries elsewhere — though this should be read as an
observation, not a claimed mechanism.

**Final results (5-fold CV, refined resampling):**

| Class | RF Precision | RF Recall | RF F1 | XGB Precision | XGB Recall | XGB F1 |
|---|---|---|---|---|---|---|
| BENIGN | 1.000 | 0.996 | 0.998 | 1.000 | 0.998 | 0.999 |
| Botnet | 0.411 | 0.988 | 0.580 | 0.605 | 0.994 | 0.751 |
| Brute Force | 0.970 | 0.999 | 0.984 | 0.981 | 1.000 | 0.990 |
| DDoS | 0.999 | 0.999 | 0.999 | 0.999 | 1.000 | 0.999 |
| DoS | 0.986 | 0.999 | 0.992 | 0.995 | 1.000 | 0.997 |
| Infiltration | 0.579 | 0.779 | 0.649 | 0.638 | 0.943 | 0.752 |
| PortScan | 0.988 | 0.999 | 0.994 | 0.989 | 0.999 | 0.994 |
| Web Attack | 0.839 | 0.992 | 0.909 | 0.923 | 0.997 | 0.959 |

## A Known, Honest Limitation

Infiltration's precision (0.579–0.638) remains meaningfully lower than
every other category, even after refinement. This is not treated as an
unexplained weakness: with only 36 total samples in the entire dataset
(roughly 7 per cross-validation fold), there is a hard ceiling on what
any model can reliably learn about this class. Its recall is reasonably
strong (0.78–0.94) and consistent across folds, but the sample size
constrains precision in a way no resampling strategy can fully overcome.
We report this plainly as a limitation of the underlying dataset rather
than smoothing it into an aggregate accuracy figure that would obscure it.

## Implications for Phase 2c

XGBoost outperformed Random Forest on every class that proved difficult
(Infiltration recall, Botnet precision, both before and after
refinement), and is recommended as the base classifier for the hybrid
model. Two categories — Botnet and Infiltration — remain the weakest
points in single-flow classification even after this refinement. This is
a direct, evidence-based motivation for Phase 2c's risk-scoring layer:
rather than relying on a single flow's classification alone, the
risk-scoring design should require corroborating signal (e.g. sustained
anomalous behavior, or agreement with Phase 2b's cloud-activity anomaly
detection) before raising a high-severity alert for these two categories
specifically.
