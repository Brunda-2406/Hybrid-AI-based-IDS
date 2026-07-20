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

# --- Raw CIC-IDS2017 files to load -------------------------------------
# Add filenames here as you download more subsets (Phase 2 needs more
# attack categories for multi-class classification, e.g. Brute Force,
# Botnet, Web Attack, Infiltration).
RAW_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]

PROCESSED_FILE = PROCESSED_DATA_DIR / "dataset.parquet"

# --- ML settings ---------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "Label"

# CIC-IDS2017 CSVs are notorious for inconsistent column name whitespace
# (e.g. " Label" with a leading space). preprocess.py strips this, but
# keep this constant as the canonical name to reference everywhere else.
