"""V2 — Hyperparameter tuning cu Optuna (TPE), fiecare trial logat în Weights & Biases.

Obiectiv: maximizarea AUPRC medie prin Stratified K-Fold CV pe setul de ANTRENARE.
Setul de validare și cel de test nu sunt folosite aici.

Utilizare:
    python tune.py                 # toate modelele, numărul implicit de trial-uri
    python tune.py xgboost 80      # un singur model, 80 trial-uri
W&B rulează offline implicit; pentru dashboard online: `wandb login`, apoi WANDB_MODE=online python tune.py
și la final `wandb sync wandb/offline-run-*` pentru rulările offline.
"""
from __future__ import annotations

import os
import sys
import time

import optuna
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import FEATURES, RESULTS_DIR, SEED, get_splits, save_json

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
import wandb  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


def space_xgboost(t: optuna.Trial, pos_weight: float):
    return XGBClassifier(
        n_estimators=t.suggest_int("n_estimators", 100, 800, step=50),
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=t.suggest_int("max_depth", 2, 10),
        min_child_weight=t.suggest_float("min_child_weight", 0.5, 20, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
        gamma=t.suggest_float("gamma", 1e-3, 5, log=True),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 50, log=True),
        reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
        max_delta_step=t.suggest_int("max_delta_step", 0, 5),
        scale_pos_weight=t.suggest_float("scale_pos_weight", 1, pos_weight, log=True),
        tree_method="hist", eval_metric="aucpr", n_jobs=-1, random_state=SEED,
    )


def space_lightgbm(t: optuna.Trial, pos_weight: float):
    return LGBMClassifier(
        n_estimators=t.suggest_int("n_estimators", 100, 800, step=50),
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        num_leaves=t.suggest_int("num_leaves", 8, 128, log=True),
        max_depth=t.suggest_int("max_depth", 3, 12),
        min_child_samples=t.suggest_int("min_child_samples", 5, 200, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 50, log=True),
        reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
        scale_pos_weight=t.suggest_float("scale_pos_weight", 1, pos_weight, log=True),
        n_jobs=-1, random_state=SEED, verbose=-1,
    )


def space_random_forest(t: optuna.Trial, pos_weight: float):
    cw = t.suggest_categorical("class_weight", ["none", "balanced_subsample"])
    return RandomForestClassifier(
        n_estimators=t.suggest_int("n_estimators", 100, 400, step=50),
        max_depth=t.suggest_categorical("max_depth", [8, 12, 16, 24, None]),
        min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10),
        max_features=t.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
        class_weight=None if cw == "none" else cw,
        n_jobs=-1, random_state=SEED,
    )


def space_logreg(t: optuna.Trial, pos_weight: float):
    w = t.suggest_float("pos_class_weight", 1, pos_weight, log=True)
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=t.suggest_float("C", 1e-4, 100, log=True),
        class_weight={0: 1, 1: w}, max_iter=3000,
    ))


SPACES = {  # nume: (funcție spațiu, nr. trial-uri implicit, nr. fold-uri)
    "xgboost": (space_xgboost, 40, 5),
    "lightgbm": (space_lightgbm, 40, 5),
    "random_forest": (space_random_forest, 15, 3),
    "logreg": (space_logreg, 30, 5),
}


def tune(name: str, n_trials: int | None = None):
    space, default_trials, folds = SPACES[name]
    n_trials = n_trials or default_trials
    X_train, _, _, y_train, _, _ = get_splits()
    X_train = X_train[FEATURES]
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)

    run = wandb.init(project="credit-card-fraud", group="v2-optuna", name=f"optuna-{name}",
                     config={"model": name, "n_trials": n_trials, "cv_folds": folds, "metric": "average_precision"},
                     reinit="finish_previous")

    def objective(trial: optuna.Trial) -> float:
        model = space(trial, pos_weight)
        t0 = time.time()
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        trial.set_user_attr("std", float(scores.std()))
        run.log({"trial": trial.number, "cv_auprc": scores.mean(), "cv_auprc_std": scores.std(),
                 "seconds": time.time() - t0, **{f"hp/{k}": v for k, v in trial.params.items()}})
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", study_name=name,
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_trial
    run.summary.update({"best_cv_auprc": best.value, **{f"best/{k}": v for k, v in best.params.items()}})
    run.finish()
    study.trials_dataframe().to_csv(RESULTS_DIR / f"optuna_{name}_trials.csv", index=False)
    out = {"model": name, "best_cv_auprc": best.value, "best_cv_std": best.user_attrs["std"],
           "n_trials": n_trials, "cv_folds": folds, "params": best.params}
    save_json(out, f"best_params_{name}.json")
    print(f"[{name}] best CV AUPRC = {best.value:.4f} ± {best.user_attrs['std']:.4f} | {best.params}", flush=True)
    return out


if __name__ == "__main__":
    names = [sys.argv[1]] if len(sys.argv) > 1 else list(SPACES)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for nm in names:
        tune(nm, n)
