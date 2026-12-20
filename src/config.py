"""Central settings for the fraud detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "paysim.csv"
SAMPLE_PATH = DATA_DIR / "raw" / "paysim_sample.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SEED = 42

# Time-based split on the `step` column (1 step = 1 hour in PaySim).
# train = earliest 60%, validation = next 20%, test = latest 20%.
TRAIN_FRAC = 0.6
VAL_FRAC = 0.2

# Weights for the combined risk score (must sum to 1).
ENSEMBLE_WEIGHTS = {"xgb": 0.6, "rf": 0.25, "iso": 0.15}

# Legit rows in the TRAIN split only are downsampled to this many for speed.
# Validation and test are never downsampled, so evaluation stays honest.
MAX_TRAIN_NEGATIVES = 500_000
