"""Dataset loading, feature scaling, and DataLoader utilities for MediDoc-AI."""
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "processed" / "laboratory_data_clean.csv"
MAP_PATH = ROOT / "datasets" / "processed" / "label_map.json"
MODEL_DIR = ROOT / "models"

# Single source of truth for feature order across training, notebook, and inference.
FEATURE_COLS = [
    "Age",
    "Gender_id",
    "Hemoglobin",
    "RBC",
    "WBC",
    "AST",
    "ALT",
    "Cholesterol",
    "Spirometry",
    "Creatinine",
    "Glucose",
    "Lipase",
    "Troponin",
]
SCALE_IDX = [i for i, col in enumerate(FEATURE_COLS) if col != "Gender_id"]


def set_seed(seed: int = 42) -> None:
    """Make Python, NumPy, and PyTorch results reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA GPU device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clean_data(
    data_path: Path = DATA_PATH,
    map_path: Path = MAP_PATH,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the cleaned lab CSV and disease label mapping."""
    if not data_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run `python preprocessing/data_clean.py` first."
        )
    df = pd.read_csv(data_path)
    label_map: dict[str, int] = json.loads(map_path.read_text(encoding="utf-8"))
    return df, label_map


def prepare_splits(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    dict[str, Any],
]:
    """Create stratified 70/15/15 splits and standardize using ONLY training statistics."""
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    mean = X_train[:, SCALE_IDX].mean(axis=0)
    std = X_train[:, SCALE_IDX].std(axis=0) + 1e-8

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()
    for arr in (X_train, X_val, X_test):
        arr[:, SCALE_IDX] = (arr[:, SCALE_IDX] - mean) / std

    scaler_stats = {
        "feature_cols": FEATURE_COLS,
        "scale_idx": SCALE_IDX,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler_stats


def save_scaler_stats(scaler_stats: dict[str, Any], path: Path = MODEL_DIR / "scaler_stats.json") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scaler_stats, indent=2), encoding="utf-8")


def load_scaler_stats(path: Path = MODEL_DIR / "scaler_stats.json") -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def scale_features(X: np.ndarray, scaler_stats: dict[str, Any]) -> np.ndarray:
    """Apply saved training mean/std scaling to a 2D feature array."""
    scaled = np.asarray(X, dtype=np.float32).copy()
    scale_idx = scaler_stats["scale_idx"]
    mean = np.asarray(scaler_stats["mean"], dtype=np.float32)
    std = np.asarray(scaler_stats["std"], dtype=np.float32)
    scaled[:, scale_idx] = (scaled[:, scale_idx] - mean) / std
    return scaled


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)
