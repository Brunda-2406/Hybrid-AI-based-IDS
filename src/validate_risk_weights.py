"""
Validation of risk_scoring.py's severity weights (Phase 2c).

Severity weights are value judgments about real-world impact — there is
no ground-truth label to fit them against, so "validation" here means
three different, more honest things:

  1. Face validity — do the weights' ORDERING match established security
     risk frameworks (CVSS impact categories, MITRE ATT&CK tactic
     severity), rather than being arbitrary numbers we picked?
  2. Sensitivity analysis — are conclusions (which alerts get escalated)
     robust to reasonable perturbation of the weights, or does a small
     change flip decisions unpredictably?
  3. Edge-case behavior review — does the scoring FORMULA itself behave
     sensibly at the boundaries? (This already found and fixed a real
     issue — see risk_scoring.py's CONFIDENCE_FLOOR — before this
     script was even about the weights themselves.)

Run standalone: python src/validate_risk_weights.py
"""
import copy
import random

import pandas as pd

from config import REPORTS_DIR
from risk_scoring import (
    LOG_SEVERITY_WEIGHTS,
    NETWORK_SEVERITY_WEIGHTS,
    SEVERITY_TIERS,
    score_log_event,
    score_network_event,
    severity_tier,
)

# --- 1. Face validity: alignment with established frameworks ---------------
FACE_VALIDITY_NOTES = {
    "Infiltration": "CVSS: full compromise of confidentiality+integrity+availability (highest impact tier). MITRE: represents attacker already has a persistent foothold — the worst-case outcome any of these categories represents.",
    "Botnet": "CVSS: high impact — host is compromised and remotely controlled, enabling further attacks. MITRE: Command and Control + potential for cascading impact (DDoS participation, further lateral movement).",
    "DDoS": "CVSS: availability impact at scale, typically no confidentiality/integrity loss. MITRE: Impact tactic — service disruption is real but usually reversible once mitigated.",
    "DoS": "Same reasoning as DDoS but smaller blast radius (single-target, not distributed) — scored slightly below DDoS.",
    "Web Attack": "CVSS: confidentiality/integrity impact varies by attack (XSS/SQLi/etc.), generally serious but application-scoped, not full host compromise.",
    "Brute Force": "CVSS: an attempted credential attack — impact depends entirely on whether it SUCCEEDS (Phase 2a only sees the attempt, not confirmed compromise), so scored as serious-but-not-maximal.",
    "PortScan": "CVSS: reconnaissance has no direct impact by itself — MITRE explicitly classifies scanning as a PRE-ATTACK/Recon tactic, a precursor rather than damage. Consistently ranked lowest across frameworks.",
    "BENIGN": "No impact by definition.",
    "data_exfiltration": "CVSS: confidentiality impact already REALIZED — data has left the environment. This is the only category in our taxonomy representing completed (not attempted) damage, hence highest weight.",
    "privilege_escalation": "MITRE: a direct, deliberate step toward full compromise — explicitly one tactic away from Infiltration-equivalent outcomes.",
    "credential_compromise": "MITRE: Initial Access — serious, but is the ENTRY POINT rather than the worst outcome; often precedes privilege escalation or exfiltration rather than being the final harm.",
    "resource_abuse": "Primarily a cost/availability impact (cryptomining, resource exhaustion) — no confidentiality loss, generally the least severe of the four cloud-log scenarios by standard frameworks.",
}


def print_face_validity():
    print("=" * 70)
    print("1. FACE VALIDITY — weight ordering vs. established frameworks")
    print("=" * 70)
    print("\n--- Network categories (highest to lowest weight) ---")
    for cls, weight in sorted(NETWORK_SEVERITY_WEIGHTS.items(), key=lambda x: -x[1]):
        print(f"\n  {cls} (weight={weight})")
        print(f"    {FACE_VALIDITY_NOTES.get(cls, 'No note recorded.')}")

    print("\n--- Cloud log anomaly types (highest to lowest weight) ---")
    for cls, weight in sorted(LOG_SEVERITY_WEIGHTS.items(), key=lambda x: -x[1]):
        print(f"\n  {cls} (weight={weight})")
        print(f"    {FACE_VALIDITY_NOTES.get(cls, 'No note recorded.')}")


# --- 2. Sensitivity analysis -------------------------------------------------

def perturb_weights(weights: dict, max_pct: float, seed: int) -> dict:
    rng = random.Random(seed)
    perturbed = {}
    for cls, w in weights.items():
        if w == 0:
            perturbed[cls] = 0.0
            continue
        pct_change = rng.uniform(-max_pct, max_pct)
        perturbed[cls] = round(min(1.0, max(0.0, w * (1 + pct_change))), 3)
    return perturbed


def run_sensitivity_analysis(n_trials: int = 20, max_pct: float = 0.15):
    print("\n" + "=" * 70)
    print(f"2. SENSITIVITY ANALYSIS — {n_trials} trials, weights perturbed +/-{max_pct:.0%}")
    print("=" * 70)

    from risk_scoring import _effective_confidence, is_borderline

    # Representative test cases spanning realistic confidence levels for
    # each category — this is what "alerts in practice" looks like.
    test_cases = [
        (cls, conf)
        for cls in NETWORK_SEVERITY_WEIGHTS
        if cls != "BENIGN"
        for conf in [0.5, 0.7, 0.9]
    ]

    baseline_scores = {}
    baseline_tiers = {}
    for cls, conf in test_cases:
        weight = NETWORK_SEVERITY_WEIGHTS[cls]
        score = weight * _effective_confidence(conf) * 100
        baseline_scores[(cls, conf)] = score
        baseline_tiers[(cls, conf)] = severity_tier(score)

    flip_counts = {case: 0 for case in test_cases}
    total_comparisons = 0
    tier_flips = 0

    for trial in range(n_trials):
        perturbed_weights = perturb_weights(NETWORK_SEVERITY_WEIGHTS, max_pct, seed=trial)
        for cls, conf in test_cases:
            score = perturbed_weights[cls] * _effective_confidence(conf) * 100
            tier = severity_tier(score)
            total_comparisons += 1
            if tier != baseline_tiers[(cls, conf)]:
                tier_flips += 1
                flip_counts[(cls, conf)] += 1

    flip_rate = tier_flips / total_comparisons
    print(f"\nAcross {n_trials} trials x {len(test_cases)} test cases = {total_comparisons} comparisons:")
    print(f"  Severity tier changed in {tier_flips} cases ({flip_rate:.1%})")

    if flip_rate < 0.10:
        print(f"\n  Stable: fewer than 10% of tier assignments changed under +/-{max_pct:.0%} weight")
        print(f"  perturbation — conclusions are not highly sensitive to the exact weight values chosen.")
    else:
        print(f"\n  WARNING: {flip_rate:.1%} of tier assignments are sensitive to weight perturbation —")
        print(f"  the exact weight values matter more than intended; consider widening tier boundaries")
        print(f"  or tightening weight justification.")

    # Build the full per-case results table (not just top-5 printed) and
    # save it — this is what the notebook charts, rather than hardcoded
    # numbers, so the chart always reflects a real run.
    records = []
    for cls, conf in test_cases:
        weight = NETWORK_SEVERITY_WEIGHTS[cls]
        score = baseline_scores[(cls, conf)]
        distances = [abs(score - t) for t, _ in SEVERITY_TIERS if t > 0]
        records.append({
            "category": cls, "confidence": conf, "baseline_weight": weight,
            "baseline_score": round(score, 1), "baseline_tier": baseline_tiers[(cls, conf)],
            "flip_count": flip_counts[(cls, conf)], "flip_rate": round(flip_counts[(cls, conf)] / n_trials, 3),
            "distance_to_nearest_boundary": round(min(distances), 2),
            "is_borderline": is_borderline(score),
        })

    results_df = pd.DataFrame(records).sort_values("distance_to_nearest_boundary")
    results_df.to_csv(REPORTS_DIR / "risk_sensitivity_analysis.csv", index=False)
    print(f"\nSaved full sensitivity results to {REPORTS_DIR}/risk_sensitivity_analysis.csv")

    print("\n--- Cases closest to a tier boundary (most fragile to small weight changes) ---")
    for _, row in results_df.head(5).iterrows():
        print(f"  {row['category']:15} conf={row['confidence']:.1f}  score={row['baseline_score']:5.1f}  "
              f"(within {row['distance_to_nearest_boundary']:.1f} points of a tier boundary)")

    return results_df


def save_confidence_floor_comparison():
    """Recreate the exact edge case that exposed the confidence-floor bug,
    saving before/after numbers for the notebook chart."""
    from risk_scoring import CONFIDENCE_FLOOR

    cases = [("Infiltration", 0.95), ("Infiltration", 0.70), ("Infiltration", 0.55),
             ("Infiltration", 0.40), ("Botnet", 0.55), ("PortScan", 0.95)]

    records = []
    for cls, conf in cases:
        weight = NETWORK_SEVERITY_WEIGHTS[cls]
        before_score = weight * conf * 100  # pre-fix formula: no floor
        after_result = score_network_event(cls, conf)  # current (fixed) formula
        records.append({
            "category": cls, "confidence": conf,
            "score_before_fix": round(before_score, 1), "tier_before_fix": severity_tier(before_score),
            "score_after_fix": after_result["risk_score"], "tier_after_fix": after_result["severity"],
        })

    df = pd.DataFrame(records)
    df.to_csv(REPORTS_DIR / "confidence_floor_before_after.csv", index=False)
    print(f"Saved confidence-floor before/after comparison to {REPORTS_DIR}/confidence_floor_before_after.csv")
    return df


def run():
    print_face_validity()
    run_sensitivity_analysis()
    save_confidence_floor_comparison()

    print("\n" + "=" * 70)
    print("3. EDGE-CASE FIX ALREADY APPLIED (see risk_scoring.py)")
    print("=" * 70)
    print(
        "\nCONFIDENCE_FLOOR=0.5 was added after this validation process found "
        "that low model confidence could fully suppress even the most severe "
        "attack type's score (Infiltration at 40% confidence scored the same "
        "tier as PortScan at 95% confidence, before the fix). See "
        "risk_scoring.py's CONFIDENCE_FLOOR comment for the full reasoning."
    )


if __name__ == "__main__":
    run()
