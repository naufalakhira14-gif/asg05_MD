import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

from config.config import (
    DATA_RAW_DIR,
    DATA_ING_DIR,
    TARGET_COL,
    DROP_COLS,
    TEST_SIZE,
    RANDOM_STATE
)

# =========================
# INGEST DATA (copy raw → ingested)
# =========================
def ingest_data():
    DATA_ING_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = DATA_RAW_DIR / "train.csv"
    ing_path = DATA_ING_DIR / "train.csv"

    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found")

    df = pd.read_csv(raw_path)
    df.to_csv(ing_path, index=False)

    print(f"Data berhasil di-ingest ke {ing_path}")


# =========================
# LOAD DATA (pakai ingested)
# =========================
def load_frame() -> pd.DataFrame:
    path = DATA_ING_DIR / "train.csv"

    if not path.exists():
        raise FileNotFoundError("Data belum di-ingest. Jalankan ingest_data() dulu.")

    df = pd.read_csv(path)

    # drop kolom yang tidak dipakai
    df = df.drop(columns=DROP_COLS)

    return df


# =========================
# SPLIT FEATURES & TARGET
# =========================
def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


# =========================
# TRAIN TEST SPLIT
# =========================
def split_train_test(X: pd.DataFrame, y: pd.Series):
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )