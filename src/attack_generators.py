"""
Phase 4 / Improvement 1 + 3 — multiple independent attack generators.

The Phase 2b generator produces ONE pattern per threat scenario. A
detector (or a threshold, or a risk weight) tuned against one pattern
only proves it recognises that pattern. This module instead provides
several independent *mechanisms* per MITRE-mapped scenario, split into
two generator FAMILIES:

  Family "A"  — development / evaluation generator. Louder, cleaner
                versions of each mechanism (e.g. exfiltration as a big
                burst). Everything that is tuned (thresholds, feature
                choices, supervised models) may look at Family A.
  Family "B"  — held-out generator. Same four scenarios and the same
                MITRE mapping, but different *behaviour*: low-and-slow
                timing, daytime activity, other regions/resources,
                single giant events. Nothing is tuned on B. Reporting
                B results supports the claim "evaluated against
                behavioural variations not represented in development".

Exfiltration is implemented along the four axes in the project brief:
    sudden large transfer / unusual destination region /
    unusual resource access / unusual transfer frequency
in both families (A = loud, B = stealthy).

HONEST SCOPE: both families are written by the same team, so B is
"held-out variants", not "real-world unseen attacks". Say that in the
report.

Every row returned carries three extra evaluation-only columns:
    attack_variant, generator_family, incident_id
(the detector must never see them).
"""
from datetime import timedelta

import numpy as np

from cloud_log_schema import AnomalyType, EventType, REGIONS

FAMILIES = ("A", "B")

# ---------------------------------------------------------------------
# Resource model (needed for "unusual resource access")
# ---------------------------------------------------------------------
DEPT_BY_ROLE = {"developer": "eng", "analyst": "data", "admin": "ops", "support": "cs", "contractor": "ext"}
SENSITIVE_RESOURCES = ["vault/secrets", "backup/db-dumps", "hr/payroll", "finance/ledger", "prod/customer-pii"]
ADMIN_RESOURCES = ["iam_policy", "user_mgmt", "network_acl"]


def resource_pool(dept: str) -> list:
    return [f"store/{dept}/{k}" for k in range(10)]


def usual_resources(user_id: str, role: str) -> list:
    """The 3 storage resources a user normally touches. Deterministic per
    user_id so normal generation and attack generation agree."""
    seed = int(user_id.split("_")[1]) + 1000
    r = np.random.RandomState(seed)
    pool = resource_pool(DEPT_BY_ROLE[role])
    return [pool[i] for i in r.choice(len(pool), size=3, replace=False)]


def _other_dept_resource(user, rng) -> str:
    depts = [d for d in set(DEPT_BY_ROLE.values()) if d != DEPT_BY_ROLE[user.role]]
    d = depts[rng.randint(len(depts))]
    pool = resource_pool(d)
    return pool[rng.randint(len(pool))]


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def _row(user, ts, event_type, rng, *, region=None, outcome="success", resource=None,
         resource_count=None, bytes_transferred=None, instance_count=None,
         requested_role=None, anomalous=True):
    return {
        "timestamp": ts,
        "user_id": user.user_id,
        "role": user.role,
        "event_type": event_type.value,
        "source_region": str(region) if region is not None else str(user.home_region),
        "outcome": outcome,
        "resource": resource,
        "resource_count": resource_count,
        "bytes_transferred": bytes_transferred,
        "instance_count": instance_count,
        "requested_role": requested_role,
        "session_id": f"{rng.randint(0, 16 ** 8):08x}",
        "is_anomalous": anomalous,
        "anomaly_type": "",  # filled by generate_incident
    }


def _foreign(user, rng) -> str:
    opts = [r for r in REGIONS if r != user.home_region]
    return opts[rng.randint(len(opts))]


def _odd_hour(user, rng) -> int:
    s, e = user.typical_login_hour_start, user.typical_login_hour_end
    hours = [h for h in range(24) if not (s - 2 <= h <= e + 2)]
    return int(hours[rng.randint(len(hours))])


def _day_hour(user, rng) -> int:
    s, e = user.typical_login_hour_start, user.typical_login_hour_end
    return int(rng.uniform(s + 1, max(s + 2, e - 1)))


def _t0(day, hour, rng):
    return day.replace(hour=int(hour), minute=int(rng.uniform(0, 59)), second=int(rng.uniform(0, 59)))


def _gap(rng, lo_hi):
    lo, hi = lo_hi
    return timedelta(seconds=float(rng.uniform(lo, hi)))


def _pick(rng, seq):
    return seq[rng.randint(len(seq))]


# ---------------------------------------------------------------------
# DATA EXFILTRATION (T1567 / T1530)
# ---------------------------------------------------------------------
def _file_burst(user, rng, t0, n, gap_s, mult, rc, resource_fn, region=None):
    rows, t = [], t0
    for i in range(n):
        rows.append(_row(
            user, t, EventType.FILE_ACCESS, rng, region=region, resource=resource_fn(),
            resource_count=int(rng.randint(rc[0], rc[1])),
            bytes_transferred=float(user.typical_file_access_mb * rng.uniform(*mult)),
        ))
        t = t + _gap(rng, gap_s)
    return rows


def exfil_A_volume_burst(user, day, rng):  # sudden large transfer
    usual = usual_resources(user.user_id, user.role)
    return _file_burst(user, rng, _t0(day, rng.uniform(0, 23), rng), int(rng.randint(5, 15)),
                       (110, 130), (15, 40), (20, 80), lambda: _pick(rng, usual))


def exfil_A_unusual_region(user, day, rng):  # unusual destination region
    usual = usual_resources(user.user_id, user.role)
    return _file_burst(user, rng, _t0(day, _odd_hour(user, rng), rng), int(rng.randint(4, 9)),
                       (150, 210), (2, 4), (5, 20), lambda: _pick(rng, usual), region=_foreign(user, rng))


def exfil_A_unusual_resource(user, day, rng):  # unusual resource access
    return _file_burst(user, rng, _t0(day, rng.uniform(8, 18), rng), int(rng.randint(6, 13)),
                       (100, 140), (2, 3.5), (10, 30), lambda: _pick(rng, SENSITIVE_RESOURCES))


def exfil_A_high_frequency(user, day, rng):  # unusual transfer frequency
    usual = usual_resources(user.user_id, user.role)
    return _file_burst(user, rng, _t0(day, rng.uniform(9, 17), rng), int(rng.randint(25, 46)),
                       (40, 90), (1.0, 1.8), (1, 4), lambda: _pick(rng, usual))


def exfil_B_low_and_slow(user, day, rng):  # volume spread over ~6h
    usual = usual_resources(user.user_id, user.role)
    return _file_burst(user, rng, _t0(day, _day_hour(user, rng), rng), int(rng.randint(8, 15)),
                       (1500, 3000), (5, 10), (3, 8), lambda: _pick(rng, usual))


def exfil_B_cross_region_daytime(user, day, rng):  # foreign region, business hours, other dept data
    return _file_burst(user, rng, _t0(day, _day_hour(user, rng), rng), int(rng.randint(3, 7)),
                       (500, 700), (6, 12), (10, 30), lambda: _other_dept_resource(user, rng),
                       region=_foreign(user, rng))


def exfil_B_single_giant(user, day, rng):  # one or two enormous transfers
    usual = usual_resources(user.user_id, user.role)
    return _file_burst(user, rng, _t0(day, rng.uniform(0, 23), rng), int(rng.randint(1, 3)),
                       (600, 1200), (50, 100), (100, 200), lambda: _pick(rng, usual))


def exfil_B_mixed_signals(user, day, rng):  # moderate volume + sensitive resource, home region
    return _file_burst(user, rng, _t0(day, _day_hour(user, rng), rng), int(rng.randint(8, 13)),
                       (300, 480), (3, 6), (8, 20), lambda: _pick(rng, SENSITIVE_RESOURCES))


# ---------------------------------------------------------------------
# CREDENTIAL COMPROMISE (T1078 / T1110)
# ---------------------------------------------------------------------
def _fail_run(user, rng, t0, n, gap_s, region):
    rows, t = [], t0
    for _ in range(n):
        rows.append(_row(user, t, EventType.LOGIN, rng, region=region, outcome="failure"))
        t = t + _gap(rng, gap_s)
    return rows, t


def cred_A_bruteforce_then_success(user, day, rng):
    region = _foreign(user, rng)
    rows, t = _fail_run(user, rng, _t0(day, _odd_hour(user, rng), rng), int(rng.randint(3, 8)), (18, 22), region)
    rows.append(_row(user, t + timedelta(seconds=30), EventType.LOGIN, rng, region=region))
    return rows


def cred_A_impossible_travel(user, day, rng):
    t0 = _t0(day, _day_hour(user, rng), rng)
    region = _foreign(user, rng)
    rows = [_row(user, t0, EventType.LOGIN, rng, anomalous=False)]  # legitimate login at home
    t = t0 + timedelta(minutes=float(rng.uniform(3, 15)))
    rows.append(_row(user, t, EventType.LOGIN, rng, region=region))
    for _ in range(int(rng.randint(2, 5))):
        t = t + _gap(rng, (60, 180))
        rows.append(_row(user, t, EventType.API_CALL, rng, region=region))
    return rows


def cred_A_foreign_success_only(user, day, rng):
    return [_row(user, _t0(day, _odd_hour(user, rng), rng), EventType.LOGIN, rng, region=_foreign(user, rng))]


def cred_B_slow_spray(user, day, rng):  # failures spread out so a 5-minute window never sees more than one
    region = _foreign(user, rng)
    rows, t = _fail_run(user, rng, _t0(day, _day_hour(user, rng), rng), int(rng.randint(6, 11)), (480, 900), region)
    rows.append(_row(user, t + timedelta(seconds=60), EventType.LOGIN, rng, region=region))
    return rows


def cred_B_home_region_stuffing(user, day, rng):  # same region, same hours as the real user
    rows, t = _fail_run(user, rng, _t0(day, _day_hour(user, rng), rng), int(rng.randint(5, 13)), (15, 40), user.home_region)
    rows.append(_row(user, t + timedelta(seconds=20), EventType.LOGIN, rng))
    return rows


def cred_B_business_hours_takeover(user, day, rng):  # no failures at all, foreign region, daytime
    region = _foreign(user, rng)
    t = _t0(day, _day_hour(user, rng), rng)
    rows = [_row(user, t, EventType.LOGIN, rng, region=region)]
    for _ in range(int(rng.randint(3, 8))):
        t = t + _gap(rng, (120, 300))
        rows.append(_row(user, t, EventType.API_CALL, rng, region=region))
    return rows


# ---------------------------------------------------------------------
# PRIVILEGE ESCALATION (T1098)
# ---------------------------------------------------------------------
def priv_A_direct_admin(user, day, rng):
    ts = _t0(day, rng.uniform(9, 18), rng)
    return [_row(user, ts, EventType.ADMIN_ACTION, rng, resource="iam_policy", requested_role="admin")]


def priv_A_failed_then_success(user, day, rng):
    rows, t = [], _t0(day, rng.uniform(9, 18), rng)
    for _ in range(int(rng.randint(2, 5))):
        rows.append(_row(user, t, EventType.ADMIN_ACTION, rng, outcome="failure", resource=_pick(rng, ADMIN_RESOURCES), requested_role="admin"))
        t = t + _gap(rng, (30, 60))
    rows.append(_row(user, t, EventType.ADMIN_ACTION, rng, resource=_pick(rng, ADMIN_RESOURCES), requested_role="admin"))
    return rows


def priv_A_offhours_admin(user, day, rng):
    return [_row(user, _t0(day, _odd_hour(user, rng), rng), EventType.ADMIN_ACTION, rng,
                 resource=_pick(rng, ADMIN_RESOURCES), requested_role="admin")]


def priv_B_api_policy_change(user, day, rng):  # done through the API, not an admin_action event
    rows, t = [], _t0(day, _day_hour(user, rng), rng)
    for _ in range(int(rng.randint(1, 4))):
        rows.append(_row(user, t, EventType.API_CALL, rng, resource="iam_policy", requested_role="admin"))
        t = t + _gap(rng, (240, 360))
    return rows


def priv_B_role_creep(user, day, rng):  # a few hours, stepping up gradually
    n = int(rng.randint(3, 7))
    rows, t = [], _t0(day, _day_hour(user, rng), rng)
    for i in range(n):
        role = "support" if i < n // 2 else "admin"
        rows.append(_row(user, t, EventType.ADMIN_ACTION, rng, resource=_pick(rng, ADMIN_RESOURCES), requested_role=role))
        t = t + _gap(rng, (2400, 5400))
    return rows


def priv_B_burst_admin_actions(user, day, rng):
    rows, t = [], _t0(day, rng.uniform(9, 18), rng)
    for _ in range(int(rng.randint(6, 13))):
        rows.append(_row(user, t, EventType.ADMIN_ACTION, rng, resource=_pick(rng, ADMIN_RESOURCES), requested_role="admin"))
        t = t + _gap(rng, (40, 100))
    return rows


# ---------------------------------------------------------------------
# RESOURCE ABUSE (T1496)
# ---------------------------------------------------------------------
def _vm_run(user, rng, t0, n, gap_s, inst, region_fn):
    rows, t = [], t0
    for _ in range(n):
        rows.append(_row(user, t, EventType.VM_CREATE, rng, region=region_fn(),
                         instance_count=int(rng.randint(inst[0], inst[1]))))
        t = t + _gap(rng, gap_s)
    return rows


def abuse_A_burst_vm(user, day, rng):
    return _vm_run(user, rng, _t0(day, rng.uniform(0, 23), rng), int(rng.randint(3, 8)), (170, 190),
                   (10, 50), lambda: _pick(rng, REGIONS))


def abuse_A_foreign_region_vm(user, day, rng):
    region = _foreign(user, rng)
    return _vm_run(user, rng, _t0(day, rng.uniform(0, 23), rng), int(rng.randint(4, 9)), (200, 280),
                   (8, 21), lambda: region)


def abuse_A_small_nonadmin_vm(user, day, rng):
    return _vm_run(user, rng, _t0(day, rng.uniform(9, 18), rng), int(rng.randint(2, 5)), (300, 600),
                   (3, 9), lambda: user.home_region)


def abuse_B_slow_miner(user, day, rng):  # a few instances every ~30 minutes
    return _vm_run(user, rng, _t0(day, rng.uniform(7, 16), rng), int(rng.randint(8, 15)), (1500, 2700),
                   (1, 4), lambda: user.home_region)


def abuse_B_single_huge(user, day, rng):
    return _vm_run(user, rng, _t0(day, rng.uniform(0, 23), rng), 1, (1, 2), (150, 301), lambda: user.home_region)


def abuse_B_offhours_cluster(user, day, rng):
    return _vm_run(user, rng, _t0(day, _odd_hour(user, rng), rng), int(rng.randint(4, 9)), (360, 600),
                   (6, 16), lambda: user.home_region)


# ---------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------
GENERATORS = {
    "A": {
        AnomalyType.DATA_EXFILTRATION.value: [
            ("volume_burst", exfil_A_volume_burst), ("unusual_region", exfil_A_unusual_region),
            ("unusual_resource", exfil_A_unusual_resource), ("high_frequency", exfil_A_high_frequency)],
        AnomalyType.CREDENTIAL_COMPROMISE.value: [
            ("bruteforce_then_success", cred_A_bruteforce_then_success), ("impossible_travel", cred_A_impossible_travel),
            ("foreign_success_only", cred_A_foreign_success_only)],
        AnomalyType.PRIVILEGE_ESCALATION.value: [
            ("direct_admin", priv_A_direct_admin), ("failed_then_success", priv_A_failed_then_success),
            ("offhours_admin", priv_A_offhours_admin)],
        AnomalyType.RESOURCE_ABUSE.value: [
            ("burst_vm", abuse_A_burst_vm), ("foreign_region_vm", abuse_A_foreign_region_vm),
            ("small_nonadmin_vm", abuse_A_small_nonadmin_vm)],
    },
    "B": {
        AnomalyType.DATA_EXFILTRATION.value: [
            ("low_and_slow", exfil_B_low_and_slow), ("cross_region_daytime", exfil_B_cross_region_daytime),
            ("single_giant", exfil_B_single_giant), ("mixed_signals", exfil_B_mixed_signals)],
        AnomalyType.CREDENTIAL_COMPROMISE.value: [
            ("slow_spray", cred_B_slow_spray), ("home_region_stuffing", cred_B_home_region_stuffing),
            ("business_hours_takeover", cred_B_business_hours_takeover)],
        AnomalyType.PRIVILEGE_ESCALATION.value: [
            ("api_policy_change", priv_B_api_policy_change), ("role_creep", priv_B_role_creep),
            ("burst_admin_actions", priv_B_burst_admin_actions)],
        AnomalyType.RESOURCE_ABUSE.value: [
            ("slow_miner", abuse_B_slow_miner), ("single_huge", abuse_B_single_huge),
            ("offhours_cluster", abuse_B_offhours_cluster)],
    },
}

ATTACK_TYPES = [t.value for t in (AnomalyType.CREDENTIAL_COMPROMISE, AnomalyType.PRIVILEGE_ESCALATION,
                                  AnomalyType.DATA_EXFILTRATION, AnomalyType.RESOURCE_ABUSE)]


def variant_names(family: str, anomaly_type: str) -> list:
    return [name for name, _ in GENERATORS[family][anomaly_type]]


def generate_incident(family: str, anomaly_type: str, u: float, user, day, rng, incident_id: str) -> list:
    """Produce one incident. `u` in [0,1) selects the variant, so two
    families can be driven by the SAME schedule (same user/day/type) while
    behaving differently — that is what makes A-vs-B comparisons paired."""
    variants = GENERATORS[family][anomaly_type]
    name, fn = variants[min(int(u * len(variants)), len(variants) - 1)]
    rows = fn(user, day, rng)
    for r in rows:
        r["anomaly_type"] = anomaly_type if r["is_anomalous"] else "none"
        r["attack_variant"] = name if r["is_anomalous"] else "none"
        r["generator_family"] = family
        r["incident_id"] = incident_id
    return rows
