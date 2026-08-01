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

# --- Label -> category mapping (multi-class) -------------------------------
# CIC-IDS2017 raw labels are NOT clean category names — e.g. Wednesday's
# file alone contains 'DoS Hulk', 'DoS GoldenEye', 'DoS slowloris',
# 'DoS Slowhttptest', 'Heartbleed' as distinct strings, and the web attack
# file uses an en-dash ('Web Attack – Brute Force') that frequently gets
# mangled by encoding issues in these CSVs (shows up as '�' or similar).
#
# Rather than matching exact strings (fragile against encoding corruption),
# match on lowercase substrings in priority order. Order matters: more
# specific checks (ddos) must come before more general ones (dos) or
# DDoS rows would get caught by the generic "dos" check first.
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

# --- ML settings ---------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "Label"

# CIC-IDS2017 CSVs are notorious for inconsistent column name whitespace
# (e.g. " Label" with a leading space). preprocess.py strips this, but
# keep this constant as the canonical name to reference everywhere else.
