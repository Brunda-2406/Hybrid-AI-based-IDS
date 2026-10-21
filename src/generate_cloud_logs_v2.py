"""
Phase 4 — cloud log generation v2.

What changes relative to generate_cloud_logs.py (which is left untouched):

1. NORMAL BASE IS SHARED. The normal behaviour is generated once per seed
   and reused for every generator family, so a comparison between
   Generator A and Generator B differs ONLY in the attacks.
2. PAIRED ATTACK SCHEDULES. The (user, day, scenario) slots are drawn from
   a schedule that does not depend on the family; each family then
   realises the same slot with its own mechanism. Differences in results
   are therefore due to attack behaviour, not to which users got hit.
3. RICHER NORMAL BEHAVIOUR so temporal features have something real to
   separate from:
     - ~4% of logins are preceded by one failed login (typo). The old
       generator had NO normal failures, so "any failure" was a perfect
       label for credential compromise. Now a burst of failures is needed.
     - file_access / admin_action events carry a resource; each user has
       3 usual storage resources (plus ~3% visits to another resource of
       their own department).
4. ATTACK WINDOWS. Attacks occur only after TRAIN_END_DAY, so the
   training period is clean normal data (the detector is unsupervised /
   normal-only, as in Phase 2b):
        days [0, 32)   fit    (normal only; detector weights)
        days [32, 40)  calib  (normal only; clean week used to set the alert threshold)
        days [40, 50)  dev    (Generator-specific attacks; may be used for tuning)
        days [50, 60+) test   (Generator-specific attacks; never used for tuning)

Run:  python generate_cloud_logs_v2.py [--users 300] [--days 60] [--rate 0.03] [--seed 42]
"""
import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

from attack_generators import (ADMIN_RESOURCES, ATTACK_TYPES, DEPT_BY_ROLE, FAMILIES, generate_incident,
                               resource_pool, usual_resources)
from cloud_log_schema import LOG_SCHEMA_COLUMNS
from config import PROCESSED_DATA_DIR, RANDOM_SEED
from generate_cloud_logs import SIM_START, generate_normal_day, generate_user_population

TRAIN_END_DAY = 40
FIT_END_DAY = 32        # detector weights are fit on days [0,32); days [32,40) are a clean,
                        # attack-free CALIBRATION week used to set the alert threshold
DEV_END_DAY = 50
V2_EXTRA_COLUMNS = ["attack_variant", "generator_family", "incident_id"]
V2_COLUMNS = LOG_SCHEMA_COLUMNS + V2_EXTRA_COLUMNS

DEFAULT_ATTACK_RATE = 0.03  # per user-day inside the dev/test windows (higher than the 1% of Phase 2b so
                            # that per-variant results are not based on a handful of incidents)
TYPO_RATE = 0.04
OWN_DEPT_NEW_RESOURCE_RATE = 0.03


def _enrich_normal_day(user, rows, rng):
    usual = usual_resources(user.user_id, user.role)
    pool = resource_pool(DEPT_BY_ROLE[user.role])
    out = []
    for row in rows:
        row["source_region"] = str(row["source_region"])
        row["attack_variant"], row["generator_family"], row["incident_id"] = "none", "normal", ""
        if row["event_type"] == "file_access":
            if rng.uniform() < OWN_DEPT_NEW_RESOURCE_RATE:
                row["resource"] = pool[rng.randint(len(pool))]
            else:
                row["resource"] = usual[rng.randint(len(usual))]
        elif row["event_type"] == "admin_action":
            row["resource"] = ADMIN_RESOURCES[rng.randint(len(ADMIN_RESOURCES))]
        elif row["event_type"] == "login" and rng.uniform() < TYPO_RATE:
            typo = dict(row)
            typo["timestamp"] = row["timestamp"] - timedelta(seconds=float(rng.uniform(30, 90)))
            typo["outcome"] = "failure"
            typo["session_id"] = f"{rng.randint(0, 16 ** 8):08x}"
            out.append(typo)
        out.append(row)
    return out


def generate_normal_base(n_users: int = 300, n_days: int = 60, seed: int = RANDOM_SEED):
    """Returns (users, list_of_normal_rows). Deterministic in `seed`."""
    rng = np.random.RandomState(seed)
    users = generate_user_population(n_users, rng)
    rows = []
    for d in range(n_days):
        day = SIM_START + timedelta(days=d)
        for u in users:
            rows.extend(_enrich_normal_day(u, generate_normal_day(u, day, rng), rng))
    return users, rows


def build_attack_schedule(users, first_day: int, last_day: int, rate: float, seed: int) -> list:
    """Family-independent slots. `u` picks the variant inside whichever
    family realises the slot; `slot_seed` seeds that realisation."""
    rng = np.random.RandomState(seed + 7919)
    slots = []
    for d in range(first_day, last_day + 1):
        for ui, user in enumerate(users):
            if rng.uniform() < rate:
                types = [t for t in ATTACK_TYPES if not (user.is_privileged and t == "privilege_escalation")]
                slots.append({
                    "user_idx": ui, "day": d, "anomaly_type": types[rng.randint(len(types))],
                    "u": float(rng.uniform()), "slot_seed": int(rng.randint(0, 2 ** 31 - 1)),
                })
    return slots


def inject_attacks(users, slots: list, family: str) -> list:
    rows = []
    for k, s in enumerate(slots):
        user = users[s["user_idx"]]
        day = SIM_START + timedelta(days=s["day"])
        rng = np.random.RandomState(s["slot_seed"])
        inc = f"inc_{family}_{k:05d}"
        rows.extend(generate_incident(family, s["anomaly_type"], s["u"], user, day, rng, inc))
    return rows


def assemble(normal_rows: list, attack_rows: list) -> pd.DataFrame:
    df = pd.DataFrame(normal_rows + attack_rows)[V2_COLUMNS]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def build_paired_datasets(n_users: int = 300, n_days: int = 60, rate: float = DEFAULT_ATTACK_RATE,
                          seed: int = RANDOM_SEED, families=FAMILIES):
    """Returns (users, {family: DataFrame}). The normal rows are identical
    across families; only the injected attacks differ."""
    users, normal_rows = generate_normal_base(n_users, n_days, seed)
    slots = build_attack_schedule(users, TRAIN_END_DAY, n_days - 1, rate, seed)
    return users, {fam: assemble(normal_rows, inject_attacks(users, slots, fam)) for fam in families}


# ---- window helpers --------------------------------------------------
def window_masks(df: pd.DataFrame) -> dict:
    t_end = SIM_START + timedelta(days=TRAIN_END_DAY)
    d_end = SIM_START + timedelta(days=DEV_END_DAY)
    ts = df["timestamp"]
    f_end = SIM_START + timedelta(days=FIT_END_DAY)
    return {"train": (ts < t_end).values, "fit": (ts < f_end).values,
            "calib": ((ts >= f_end) & (ts < t_end)).values,
            "dev": ((ts >= t_end) & (ts < d_end)).values, "test": (ts >= d_end).values}


def save_df(df: pd.DataFrame, path_stem) -> str:
    """Parquet when pyarrow/fastparquet is available (as in the rest of the
    project), CSV.GZ otherwise."""
    try:
        p = f"{path_stem}.parquet"
        df.to_parquet(p, index=False)
    except ImportError:
        p = f"{path_stem}.csv.gz"
        df.to_csv(p, index=False)
    return p


def summarize(df: pd.DataFrame, name: str):
    a = df[df["is_anomalous"]]
    print(f"\n=== {name}: {len(df):,} rows, {a['incident_id'].nunique()} incidents, {len(a):,} anomalous rows ===")
    print(a.groupby(["anomaly_type", "attack_variant"])["incident_id"].nunique().to_string())


def run(n_users, n_days, rate, seed):
    users, dfs = build_paired_datasets(n_users, n_days, rate, seed)
    for fam, df in dfs.items():
        summarize(df, f"Generator {fam}")
        print("saved", save_df(df, PROCESSED_DATA_DIR / f"cloud_logs_v2_gen{fam}"))
    return dfs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--rate", type=float, default=DEFAULT_ATTACK_RATE)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    a = ap.parse_args()
    run(a.users, a.days, a.rate, a.seed)
