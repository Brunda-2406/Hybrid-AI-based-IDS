"""
Validation for the mock cloud console (Phase 2d extension).

Question answered: when a human drives the console through each attack
scenario, does the detector actually flag the resulting events — and how
often does ordinary console use trigger a false alarm?

Method: for each scenario, build events with EXACTLY the same recipe as
console.html (the constants below mirror its JavaScript), score each one
with the dashboard's own scoring function (dashboard_data.
score_live_log_event — the same code path the Live Monitor uses), and
report the flagged rate with a simple count.

Includes two deliberate probes of the single-event design:
  * brute_force_home_daytime: wrong passwords from the user's HOME
    region at a NORMAL hour. The detector has no failed-login-COUNT
    feature (it scores each event alone), so this tests whether the
    failure outcome by itself is enough. The result is recorded either
    way, not assumed.
  * single_failed_login_foreign_odd: ONE failed login from a foreign
    region at 03:00, to show which signal actually drives the flag.
Plus size/role probes: 2x vs 5x the user's usual download volume, and a
non-admin launching one VM (a role/event combination that never occurs
in the simulator's normal data).

Run (from src/, after train_anomaly_detector.py has produced the model):

    python validate_console_scenarios.py [--trials 50] [--seed 42]

Writes reports/console_scenario_validation.csv.
"""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

import dashboard_data as dd
from cloud_log_schema import REGIONS
from config import REPORTS_DIR
from generate_console import pick_demo_users

# Event-label mapping — mirrors ATTACK_LABEL in console.html
ATTACK_LABEL = {"login": "credential_compromise", "file_access": "data_exfiltration",
                "admin_action": "privilege_escalation", "vm_create": "resource_abuse"}


def make_event(user, event_type, hour, region, attacker, rng, **fields):
    """Mirror of buildEvent() in console.html."""
    ts = datetime(2026, 10, 16, hour, int(rng.integers(0, 60)), int(rng.integers(0, 60)))
    label = ATTACK_LABEL[event_type] if attacker else "normal"
    row = {
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": user["user_id"], "role": user["role"], "event_type": event_type,
        "source_region": region, "outcome": "success",
        "resource": None, "resource_count": None, "bytes_transferred": None,
        "instance_count": None, "requested_role": None,
        "session_id": f"{int(rng.integers(0, 16**8)):08x}",
        "is_anomalous": attacker, "anomaly_type": label if attacker else "none",
    }
    row.update(fields)
    return {"event_category": "cloud_log", "true_label": label, "event": row}


def foreign(user):
    return next(r for r in REGIONS if r != user["home_region"])


def mb_for(user, kind, rng):
    t = user["typical_file_access_mb"]
    if kind == "small":
        return round(t * rng.uniform(0.8, 1.2), 2)
    if kind == "medium":
        return round(t * 2, 2)
    if kind == "five":
        return round(t * 5, 2)  # not a console option; probes the size boundary
    return round(t * rng.uniform(15, 40), 2)  # huge


def objects_for(user, mb, rng):
    return int(rng.integers(20, 81)) if mb >= 10 * user["typical_file_access_mb"] else int(rng.integers(1, 6))


def scenarios(users, rng):
    """Yield (scenario_name, is_attack, event) for every console recipe."""
    dev = next(u for u in users if u["role"] == "developer")
    admin = next(u for u in users if u["role"] == "admin")
    nonpriv = [u for u in users if not u["is_privileged"]]

    for u in users:
        # ---- normal console use (should NOT flag) ----
        yield "normal_login", False, make_event(u, "login", 13, u["home_region"], False, rng)
        mb = mb_for(u, "small", rng)
        if u["role"] != "admin":
            yield "normal_small_download", False, make_event(
                u, "file_access", 13, u["home_region"], False, rng,
                bytes_transferred=mb, resource_count=objects_for(u, mb, rng))
    yield "normal_admin_panel_by_admin", False, make_event(
        admin, "admin_action", 13, admin["home_region"], False, rng, requested_role="admin", resource="iam_policy")
    yield "normal_vm_launch_by_admin", False, make_event(
        admin, "vm_create", 13, admin["home_region"], False, rng, instance_count=1)

    # ---- the four attack recipes (SHOULD flag) ----
    u = dev
    yield "attack_credential_failed_login", True, make_event(
        u, "login", 3, foreign(u), True, rng, outcome="failure")
    yield "attack_credential_success_after", True, make_event(
        u, "login", 3, foreign(u), True, rng, outcome="success")
    mb = mb_for(u, "huge", rng)
    yield "attack_exfil_huge_download", True, make_event(
        u, "file_access", 13, u["home_region"], True, rng,
        bytes_transferred=mb, resource_count=objects_for(u, mb, rng))
    for v in nonpriv:
        yield "attack_priv_esc_nonprivileged_admin", True, make_event(
            v, "admin_action", 13, v["home_region"], True, rng, requested_role="admin", resource="iam_policy")
    yield "attack_resource_abuse_25_vms", True, make_event(
        admin, "vm_create", 13, admin["home_region"], True, rng, instance_count=25)

    # ---- probes of the single-event design ----
    yield "probe_brute_force_home_daytime", True, make_event(
        u, "login", 13, u["home_region"], True, rng, outcome="failure")
    yield "probe_single_failed_login_foreign_odd", True, make_event(
        u, "login", 3, foreign(u), True, rng, outcome="failure")
    yield "probe_medium_download_2x", False, make_event(
        u, "file_access", 13, u["home_region"], False, rng,
        bytes_transferred=mb_for(u, "medium", rng), resource_count=3)
    yield "probe_download_5x", True, make_event(
        u, "file_access", 13, u["home_region"], True, rng,
        bytes_transferred=mb_for(u, "five", rng), resource_count=3)
    yield "probe_nonadmin_vm_launch_1", False, make_event(
        u, "vm_create", 13, u["home_region"], False, rng, instance_count=1)


def run(trials: int, seed: int):
    rng = np.random.default_rng(seed)
    users = pick_demo_users()
    model, prep = dd.load_autoencoder()

    records = []
    for t in range(trials):
        for name, is_attack, payload in scenarios(users, rng):
            res = dd.score_live_log_event(payload, model, prep)
            records.append({
                "trial": t, "scenario": name, "is_attack": is_attack,
                "user_id": payload["event"]["user_id"],
                "flagged": res["flagged"], "reconstruction_error": res["reconstruction_error"],
                "threshold": res["threshold"], "risk_score": res["risk_score"], "severity": res["severity"],
            })
    df = pd.DataFrame(records)

    summary = (df.groupby(["scenario", "is_attack"])
                 .agg(n=("flagged", "size"), flagged_rate=("flagged", "mean"),
                      mean_error=("reconstruction_error", "mean"), mean_risk=("risk_score", "mean"))
                 .round(3).reset_index().sort_values(["is_attack", "scenario"], ascending=[False, True]))

    out = REPORTS_DIR / "console_scenario_validation.csv"
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print(f"\nThreshold (global): {df['threshold'].iloc[0]}")
    print(f"Saved {out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run(args.trials, args.seed)
