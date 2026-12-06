"""V1 — modele de bază (parametri impliciți) și strategii de tratare a dezechilibrului.

Pentru fiecare model:
  * AUPRC prin 5-fold Stratified CV pe setul de antrenare (medie ± deviație standard);
  * metrici pe setul de validare (prag 0.5).
Rezultatele sunt logate în Weights & Biases (offline implicit) și în results/v1_results.json.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import FEATURES, RESULTS_DIR, SEED, get_splits, metrics_at, save_json

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
import wandb  # noqa: E402

N_JOBS = -1


def models(pos_weight: float):
    lr = lambda **kw: LogisticRegression(max_iter=2000, **kw)  # noqa: E731
    return {
        "Dummy (clasa majoritară)": DummyClassifier(strategy="prior"),
        "LogReg": make_pipeline(StandardScaler(), lr()),
        "LogReg + class_weight": make_pipeline(StandardScaler(), lr(class_weight="balanced")),
        "LogReg + SMOTE": ImbPipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("lr", lr())]),
        "LogReg + Undersampling": ImbPipeline([("sc", StandardScaler()), ("rus", RandomUnderSampler(random_state=SEED)), ("lr", lr())]),
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=N_JOBS, random_state=SEED),
        "XGBoost": XGBClassifier(n_jobs=N_JOBS, random_state=SEED, eval_metric="aucpr", tree_method="hist"),
        "XGBoost + scale_pos_weight": XGBClassifier(n_jobs=N_JOBS, random_state=SEED, eval_metric="aucpr",
                                                    tree_method="hist", scale_pos_weight=pos_weight),
        # Notă: XGBoost/LightGBM neponderate, cu learning_rate implicit, diverg numeric pe acest set
        # (predicții blocate la ~0 / 1 în unele fold-uri). max_delta_step sau ponderarea clasei le stabilizează.
        "XGBoost + max_delta_step=1": XGBClassifier(n_jobs=N_JOBS, random_state=SEED, eval_metric="aucpr",
                                                    tree_method="hist", max_delta_step=1),
        "LightGBM": LGBMClassifier(n_jobs=N_JOBS, random_state=SEED, verbose=-1),
        "LightGBM + class_weight": LGBMClassifier(n_jobs=N_JOBS, random_state=SEED, verbose=-1,
                                                  class_weight="balanced"),
    }


def main():
    X_train, X_val, _, y_train, y_val, _ = get_splits()
    X_train, X_val = X_train[FEATURES], X_val[FEATURES]
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = []
    for name, model in models(pos_weight).items():
        t0 = time.time()
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_val)[:, 1]
        m = metrics_at(y_val, scores, 0.5)
        row = {"model": name, "cv_auprc_mean": float(cv_scores.mean()), "cv_auprc_std": float(cv_scores.std()),
               **{f"val_{k}": v for k, v in m.items()}, "seconds": round(time.time() - t0, 1)}
        results.append(row)
        print(f"{name:30s} CV AUPRC {row['cv_auprc_mean']:.4f}±{row['cv_auprc_std']:.4f} | "
              f"val AUPRC {m['auprc']:.4f} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} ({row['seconds']}s)")
        run = wandb.init(project="credit-card-fraud", group="v1-baselines", name=name, reinit="finish_previous",
                         config={"model": name, "stage": "V1"})
        run.log(row); run.finish()

    # Isolation Forest — detecție de anomalii nesupervizată (nu folosește etichetele la antrenare)
    t0 = time.time()
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED, n_jobs=N_JOBS)
    iso.fit(X_train)
    s = -iso.score_samples(X_val)
    s = (s - s.min()) / (s.max() - s.min())
    m = metrics_at(y_val, s, np.quantile(s, 1 - y_train.mean()))
    results.append({"model": "IsolationForest (nesupervizat)", "cv_auprc_mean": None, "cv_auprc_std": None,
                    **{f"val_{k}": v for k, v in m.items()}, "seconds": round(time.time() - t0, 1)})
    print(f"{'IsolationForest':30s} val AUPRC {m['auprc']:.4f} P {m['precision']:.3f} R {m['recall']:.3f}")

    save_json(results, "v1_results.json")
    pd.DataFrame(results).to_csv(RESULTS_DIR / "v1_results.csv", index=False)


if __name__ == "__main__":
    main()
