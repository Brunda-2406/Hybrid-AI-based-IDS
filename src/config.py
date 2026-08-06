"""
Central configuration — paths, constants, random seed.
Import this everywhere instead of hardcoding paths, so the whole team
stays in sync and paths don't break when someone runs from a different folder.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

for d in (PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Raw CIC-IDS2017 files to load (Phase 1: binary/3-class baseline) --
RAW_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]

# --- Full file set for Phase 2a multi-class work --------------------------
# NOTE: "Infilteration" (sic) is the actual misspelling used in the
# official CIC-IDS2017 filename — keep it as-is or load_data.py will
# raise FileNotFoundError.
ALL_RAW_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

PROCESSED_FILE = PROCESSED_DATA_DIR / "dataset.parquet"
PROCESSED_MULTICLASS_FILE = PROCESSED_DATA_DIR / "dataset_multiclass.parquet"

# --- ML settings ---------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "Label"

# --- Label -> category mapping (multi-class) -------------------------------
# CIC-IDS2017 raw labels are NOT clean category names — e.g. Wednesday's
# file alone contains 'DoS Hulk', 'DoS GoldenEye', 'DoS slowloris',
# 'DoS Slowhttptest', 'Heartbleed' as distinct strings, and the web attack
# file uses an en-dash ('Web Attack – Brute Force') that frequently gets
# mangled by encoding issues in these CSVs (shows up as garbled characters).
#
# Rather than matching exact strings (fragile against encoding corruption),
# match on lowercase substrings in priority order. Order matters: more
# specific checks (web attack) must come before more general ones
# (brute force / dos) or rows would get caught by the wrong category.
CATEGORY_KEYWORDS = [
    ("ddos", "DDoS"),
    ("portscan", "PortScan"),
    ("web attack", "Web Attack"),  # must come before "brute force" —
    ("patator", "Brute Force"),    # otherwise "Web Attack – Brute Force"
    ("brute force", "Brute Force"),  # gets caught as Brute Force instead
    ("infiltration", "Infiltration"),
    ("heartbleed", "DoS"),
    ("dos", "DoS"),  # catches DoS Hulk / GoldenEye / slowloris / Slowhttptest
    ("bot", "Botnet"),
    ("benign", "BENIGN"),
]

# Encoded label (int) -> category name. This matches LabelEncoder's output
# in preprocess_multiclass.py, which sorts classes alphabetically — do not
# reorder this list without re-checking against a fresh encoder run.
CATEGORY_LABELS = [
    "BENIGN", "Botnet", "Brute Force", "DDoS",
    "DoS", "Infiltration", "PortScan", "Web Attack",
]

# --- Phase 2b: cloud log simulation ---------------------------------------
CLOUD_LOGS_FILE = PROCESSED_DATA_DIR / "cloud_logs_simulated.parquet"
CLOUD_LOG_N_USERS = 300
CLOUD_LOG_N_DAYS = 60
CLOUD_LOG_ANOMALY_RATE = 0.01  # fraction of user-days with an injected anomaly

# Evidence from the before/after SMOTE comparison (see
# docs/phase2a_results_log.md): Botnet's recall was already ~0.99 WITHOUT
# any oversampling (capped-majority-only baseline), while oversampling it
# made precision worse in both models (RF: 0.361 -> 0.273, XGBoost:
# 0.584 -> 0.440) for essentially zero recall gain (delta ~0.000).
# Infiltration, by contrast, genuinely benefited from oversampling on both
# recall and precision. So Botnet is excluded from oversampling going
# forward — this is an evidence-driven refinement, not a default guess.
NO_OVERSAMPLE_CLASSES = [1]  # 1 = Botnet, per CATEGORY_LABELS above
