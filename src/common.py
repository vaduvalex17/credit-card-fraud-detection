"""Utilitare comune: căi, încărcarea datelor, împărțirea train/val/test și metrici."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "creditcard.csv"
SPLIT_DIR = ROOT / "data" / "splits"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"

REPO_URL = "https://github.com/vaduvalex17/credit-card-fraud-detection.git"
SEED = 42
TARGET = "Class"

for d in (SPLIT_DIR, RESULTS_DIR, FIG_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def load_raw() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Lipsește {DATA_PATH}. Rulează `python src/download_data.py` mai întâi."
        )
    return pd.read_csv(DATA_PATH)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering minimal: ora din zi și log(Amount).

    `Time` = secunde de la prima tranzacție (setul acoperă ~2 zile), deci ora din zi
    se obține modulo 86400.
    """
    df = df.copy()
    df["Hour"] = (df["Time"] // 3600) % 24
    df["LogAmount"] = np.log1p(df["Amount"])
    return df


def get_splits(test_size: float = 0.2, val_size: float = 0.2):
    """Returnează (X_train, X_val, X_test, y_train, y_val, y_test).

    - Elimină rândurile duplicate (evită scurgerea de informație între seturi).
    - Împărțire stratificată 60 / 20 / 20, deterministă (SEED fix).
    """
    df = add_features(load_raw()).drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED
    )
    rel_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


FEATURES = [f"V{i}" for i in range(1, 29)] + ["Hour", "LogAmount"]


def metrics_at(y_true, scores, threshold: float = 0.5) -> dict:
    """Metrici independente de prag (AUPRC, ROC-AUC) + metrici la pragul dat."""
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auprc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def best_f1_threshold(y_true, scores) -> float:
    """Pragul care maximizează F1 (căutat pe setul de validare, NU pe test)."""
    from sklearn.metrics import precision_recall_curve

    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f1[:-1])])


def save_json(obj, name: str) -> Path:
    path = RESULTS_DIR / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    return path
