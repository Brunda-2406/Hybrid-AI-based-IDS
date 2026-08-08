"""
Schema and threat model definitions for Phase 2b — simulated cloud
activity logs.

Four scenarios, each mapped to a real MITRE ATT&CK for Cloud technique
(grounding the "anomalies" in an actual threat model rather than
arbitrary made-up categories):

1. Credential compromise / anomalous login   — T1078, T1110
2. Privilege escalation                       — T1098
3. Data exfiltration                          — T1567, T1530
4. Resource abuse (unauthorized provisioning) — T1496

Design: a population of synthetic users, each with a stable "normal"
behavior profile (typical login hours, typical region, role, typical
data access volume). Normal logs are generated from these profiles.
Anomalies are injected as events that deviate from a SPECIFIC user's own
normal profile — not just deviating from the population average — since
that's what makes insider-threat detection meaningfully different from
simple outlier detection on raw values.
"""
from dataclasses import dataclass, field
from enum import Enum


class EventType(str, Enum):
    LOGIN = "login"
    API_CALL = "api_call"
    FILE_ACCESS = "file_access"
    VM_CREATE = "vm_create"
    ADMIN_ACTION = "admin_action"


class AnomalyType(str, Enum):
    NONE = "none"  # normal event
    CREDENTIAL_COMPROMISE = "credential_compromise"  # T1078, T1110
    PRIVILEGE_ESCALATION = "privilege_escalation"     # T1098
    DATA_EXFILTRATION = "data_exfiltration"           # T1567, T1530
    RESOURCE_ABUSE = "resource_abuse"                 # T1496


ROLES = ["developer", "analyst", "admin", "support", "contractor"]

# Fixed, exhaustive list — NOT derived from any data sample. This matters:
# normal events only ever have outcome="success" (only anomalous logins
# produce "failure"), so if this were inferred from a training set of
# normal-only data, "failure" would never be learned as a possible
# category and would silently vanish from the feature space entirely —
# dropping the single most diagnostic signal for credential-compromise
# detection before the model ever sees it.
OUTCOMES = ["success", "failure"]

# Regions used to simulate "impossible travel" for credential compromise —
# a login from a region far from the user's normal one, arriving too soon
# after their last login to be physically plausible, is a classic signal.
REGIONS = ["us-east", "us-west", "eu-west", "eu-central", "ap-south", "ap-southeast"]

# Log schema — the columns every generated log row will have. Not every
# event type populates every column (e.g. bytes_transferred is only
# meaningful for file_access) — unused fields are left as None/NaN,
# consistent with how CIC-IDS2017 flow features work for this project.
LOG_SCHEMA_COLUMNS = [
    "timestamp",
    "user_id",
    "role",
    "event_type",
    "source_region",
    "outcome",  # success / failure
    "resource",
    "resource_count",       # e.g. number of storage objects touched
    "bytes_transferred",    # for file_access / exfiltration signal
    "instance_count",       # for vm_create / resource abuse signal
    "requested_role",       # for admin_action / privilege escalation signal
    "session_id",
    "is_anomalous",         # ground truth label, for evaluation only —
                             # the anomaly detector itself should NOT see
                             # this column during training
    "anomaly_type",         # ground truth category, for evaluation only
]


@dataclass
class UserProfile:
    """A synthetic user's stable 'normal' behavior baseline. Anomalies
    are defined as deviations from a user's OWN profile, not just
    deviations from the population — this is what makes it insider-
    threat detection rather than generic outlier detection."""
    user_id: str
    role: str
    home_region: str
    typical_login_hour_start: int   # 24h clock
    typical_login_hour_end: int
    typical_daily_events: int       # baseline activity volume
    typical_file_access_mb: float   # baseline data access volume per session
    is_privileged: bool = False     # admins/support may legitimately do
                                     # admin actions — matters for reducing
                                     # false positives in the escalation
                                     # scenario
