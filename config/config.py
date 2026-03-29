from pathlib import Path

# =========================
# BASE PATH
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_ING_DIR = BASE_DIR / "data" / "ingested"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# =========================
# ARTIFACT
# =========================
ARTIFACT_PIPELINE = ARTIFACTS_DIR / "titanic_pipeline.pkl"

# =========================
# MLFLOW CONFIG (WAJIB)
# =========================
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXP_PIPELINE = "Titanic Pipeline"

# =========================
# EVALUATION
# =========================
ACCURACY_THRESHOLD = 0.7

# =========================
# DATA CONFIG
# =========================
TARGET_COL = "Transported"

DROP_COLS = ["PassengerId", "Name"]

# =========================
# TRAINING CONFIG
# =========================
TEST_SIZE = 0.2
RANDOM_STATE = 42