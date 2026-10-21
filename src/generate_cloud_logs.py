"""
Cloud activity log generator (Phase 2b).

Generates a population of synthetic users with stable "normal" behavior
profiles, produces normal activity logs from those profiles over a
simulated time period, then injects anomalies for each of the 4 threat
scenarios defined in cloud_log_schema.py — each anomaly is a deviation
from that SPECIFIC user's own profile, not just from the population
average, since that's what makes this insider-threat simulation rather
than generic outlier injection.

Run standalone: python src/generate_cloud_logs.py
"""
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from cloud_log_schema import (
    AnomalyType,
    EventType,
    LOG_SCHEMA_COLUMNS,
    REGIONS,
    ROLES,
    UserProfile,
)
from config import (
    CLOUD_LOG_ANOMALY_RATE,
    CLOUD_LOG_N_DAYS,
    CLOUD_LOG_N_USERS,
    CLOUD_LOGS_FILE,
    RANDOM_SEED,
)

SIM_START = datetime(2026, 1, 1)


def _choice(rng: np.random.RandomState, options: list, p: list = None):
    """Select an item from a list via its INDEX, not the item itself.

    numpy's rng.choice() silently coerces a list of objects into a numpy
    array — and since EventType/AnomalyType subclass str (str, Enum), numpy
    treats them as plain strings and returns a bare numpy.str_ scalar,
    stripping the Enum wrapper entirely. That breaks any code expecting
    .value on the result. Selecting by index and looking up into the
    original Python list avoids numpy touching the enum objects at all.
    """
    idx = rng.choice(len(options), p=p)
    return options[idx]


def generate_user_population(n_users: int, rng: np.random.RandomState) -> list:
    """Create synthetic users with varied, stable behavior profiles.
    Role distribution is deliberately skewed toward developer/analyst,
    with fewer admins — mirrors typical org structure and matters for
    the privilege-escalation scenario (most users legitimately never
    touch admin actions)."""
    role_probs = {"developer": 0.45, "analyst": 0.25, "support": 0.15, "contractor": 0.10, "admin": 0.05}
    roles = rng.choice(list(role_probs.keys()), size=n_users, p=list(role_probs.values()))

    users = []
    for i in range(n_users):
        role = roles[i]
        is_privileged = role in ("admin", "support")
        start_hour = int(rng.normal(9, 1.5))
        start_hour = max(5, min(start_hour, 12))
        users.append(UserProfile(
            user_id=f"user_{i:04d}",
            role=role,
            home_region=rng.choice(REGIONS),
            typical_login_hour_start=start_hour,
            typical_login_hour_end=min(start_hour + int(rng.normal(9, 1)), 23),
            typical_daily_events=max(3, int(rng.normal(12, 4))),
            typical_file_access_mb=max(1.0, rng.lognormal(mean=2.0, sigma=0.8)),
            is_privileged=is_privileged,
        ))
    return users


def _base_row(user: UserProfile, timestamp: datetime, event_type: EventType) -> dict:
    return {
        "timestamp": timestamp,
        "user_id": user.user_id,
        "role": user.role,
        "event_type": event_type.value,
        "source_region": user.home_region,
        "outcome": "success",
        "resource": None,
        "resource_count": None,
        "bytes_transferred": None,
        "instance_count": None,
        "requested_role": None,
        "session_id": str(uuid.uuid4())[:8],
        "is_anomalous": False,
        "anomaly_type": AnomalyType.NONE.value,
    }


def generate_normal_day(user: UserProfile, day: datetime, rng: np.random.RandomState) -> list:
    """Generate a normal day's activity for one user, drawn from their
    own profile — this is the baseline the anomaly detector needs to
    learn as 'normal' for each user."""
    rows = []
    login_hour = int(np.clip(
        rng.normal((user.typical_login_hour_start + user.typical_login_hour_end) / 2, 1.0),
        0, 23
    ))
    login_time = day.replace(hour=login_hour, minute=int(rng.uniform(0, 59)))

    login_row = _base_row(user, login_time, EventType.LOGIN)
    rows.append(login_row)

    n_events = max(1, int(rng.poisson(user.typical_daily_events)))
    for _ in range(n_events):
        offset_minutes = int(rng.uniform(5, 480))
        ts = login_time + timedelta(minutes=offset_minutes)

        if user.role in ("developer", "analyst"):
            event_type = _choice(rng, [EventType.API_CALL, EventType.FILE_ACCESS], p=[0.7, 0.3])
        elif user.role == "admin":
            event_type = _choice(rng, [EventType.API_CALL, EventType.ADMIN_ACTION, EventType.VM_CREATE], p=[0.5, 0.3, 0.2])
        else:
            event_type = _choice(rng, [EventType.API_CALL, EventType.FILE_ACCESS], p=[0.85, 0.15])

        row = _base_row(user, ts, event_type)
        if event_type == EventType.FILE_ACCESS:
            row["bytes_transferred"] = max(0.1, rng.normal(user.typical_file_access_mb, user.typical_file_access_mb * 0.3))
            row["resource_count"] = max(1, int(rng.poisson(3)))
        elif event_type == EventType.VM_CREATE:
            row["instance_count"] = max(1, int(rng.poisson(1)))
        elif event_type == EventType.ADMIN_ACTION:
            row["requested_role"] = user.role  # legitimate admin acting within their own role

        rows.append(row)

    return rows


def inject_credential_compromise(user: UserProfile, day: datetime, rng: np.random.RandomState) -> list:
    """T1078/T1110: several failed logins from a foreign region followed
    by a success, at an hour outside the user's normal window — the
    classic brute-force-then-breach pattern."""
    rows = []
    foreign_region = rng.choice([r for r in REGIONS if r != user.home_region])
    odd_hour = int(rng.choice([h for h in range(24) if not (user.typical_login_hour_start - 2 <= h <= user.typical_login_hour_end + 2)]))
    base_time = day.replace(hour=odd_hour, minute=int(rng.uniform(0, 59)))

    n_failures = int(rng.randint(3, 8))
    for i in range(n_failures):
        row = _base_row(user, base_time + timedelta(seconds=i * 20), EventType.LOGIN)
        row["source_region"] = foreign_region
        row["outcome"] = "failure"
        row["is_anomalous"] = True
        row["anomaly_type"] = AnomalyType.CREDENTIAL_COMPROMISE.value
        rows.append(row)

    success_row = _base_row(user, base_time + timedelta(seconds=n_failures * 20 + 30), EventType.LOGIN)
    success_row["source_region"] = foreign_region
    success_row["outcome"] = "success"
    success_row["is_anomalous"] = True
    success_row["anomaly_type"] = AnomalyType.CREDENTIAL_COMPROMISE.value
    rows.append(success_row)

    return rows


def inject_privilege_escalation(user: UserProfile, day: datetime, rng: np.random.RandomState) -> list:
    """T1098: a non-privileged user performs an admin-level action
    (e.g. IAM policy change) they've never done before."""
    ts = day.replace(hour=int(rng.uniform(9, 18)), minute=int(rng.uniform(0, 59)))
    row = _base_row(user, ts, EventType.ADMIN_ACTION)
    row["requested_role"] = "admin"
    row["resource"] = "iam_policy"
    row["is_anomalous"] = True
    row["anomaly_type"] = AnomalyType.PRIVILEGE_ESCALATION.value
    return [row]


def inject_data_exfiltration(user: UserProfile, day: datetime, rng: np.random.RandomState) -> list:
    """T1567/T1530: a burst of unusually large/numerous file_access
    events in a short window — far outside the user's own typical
    volume, not just outside the population average."""
    rows = []
    ts = day.replace(hour=int(rng.uniform(0, 23)), minute=int(rng.uniform(0, 59)))
    n_events = int(rng.randint(5, 15))
    for i in range(n_events):
        row = _base_row(user, ts + timedelta(minutes=i * 2), EventType.FILE_ACCESS)
        row["bytes_transferred"] = user.typical_file_access_mb * rng.uniform(15, 40)
        row["resource_count"] = int(rng.randint(20, 80))
        row["is_anomalous"] = True
        row["anomaly_type"] = AnomalyType.DATA_EXFILTRATION.value
        rows.append(row)
    return rows


def inject_resource_abuse(user: UserProfile, day: datetime, rng: np.random.RandomState) -> list:
    """T1496: rapid, unusually high-volume VM/resource provisioning —
    e.g. cryptomining infrastructure or attack staging."""
    rows = []
    ts = day.replace(hour=int(rng.uniform(0, 23)), minute=int(rng.uniform(0, 59)))
    n_events = int(rng.randint(3, 8))
    for i in range(n_events):
        row = _base_row(user, ts + timedelta(minutes=i * 3), EventType.VM_CREATE)
        row["instance_count"] = int(rng.randint(10, 50))
        row["source_region"] = rng.choice(REGIONS)  # often a non-home region
        row["is_anomalous"] = True
        row["anomaly_type"] = AnomalyType.RESOURCE_ABUSE.value
        rows.append(row)
    return rows


ANOMALY_INJECTORS = {
    AnomalyType.CREDENTIAL_COMPROMISE: inject_credential_compromise,
    AnomalyType.PRIVILEGE_ESCALATION: inject_privilege_escalation,
    AnomalyType.DATA_EXFILTRATION: inject_data_exfiltration,
    AnomalyType.RESOURCE_ABUSE: inject_resource_abuse,
}


def generate_logs(
    n_users: int = CLOUD_LOG_N_USERS,
    n_days: int = CLOUD_LOG_N_DAYS,
    anomaly_rate: float = CLOUD_LOG_ANOMALY_RATE,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    rng = np.random.RandomState(random_state)
    users = generate_user_population(n_users, rng)

    all_rows = []
    anomaly_types = list(ANOMALY_INJECTORS.keys())

    for day_offset in range(n_days):
        day = SIM_START + timedelta(days=day_offset)
        for user in users:
            all_rows.extend(generate_normal_day(user, day, rng))

            if rng.uniform() < anomaly_rate:
                # Privilege escalation only makes sense for non-privileged
                # users (admins doing admin actions isn't anomalous).
                eligible_types = anomaly_types if not user.is_privileged else [
                    t for t in anomaly_types if t != AnomalyType.PRIVILEGE_ESCALATION
                ]
                anomaly_type = _choice(rng, eligible_types)
                all_rows.extend(ANOMALY_INJECTORS[anomaly_type](user, day, rng))

    df = pd.DataFrame(all_rows)
    df = df[LOG_SCHEMA_COLUMNS]
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def summarize(df: pd.DataFrame) -> None:
    print(f"Total log rows: {len(df):,}")
    print(f"Unique users: {df['user_id'].nunique():,}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"\nEvent type distribution:\n{df['event_type'].value_counts()}")
    print(f"\nAnomalous rows: {df['is_anomalous'].sum():,} ({df['is_anomalous'].mean():.3%})")
    print(f"\nAnomaly type distribution (excluding normal):")
    print(df[df["is_anomalous"]]["anomaly_type"].value_counts())


def run():
    print(f"Generating logs for {CLOUD_LOG_N_USERS} users over {CLOUD_LOG_N_DAYS} days...")
    df = generate_logs()
    print("\n--- Sample Log Row ---")
    print(df.iloc[0].to_dict())
    summarize(df)

    df.to_parquet(CLOUD_LOGS_FILE, index=False)
    print(f"\nSaved to {CLOUD_LOGS_FILE}")
    return df


if __name__ == "__main__":
    run()
