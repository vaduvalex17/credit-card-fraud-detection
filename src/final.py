"""Final — reantrenează modelele cu hiperparametrii optimi, alege pragul pe VALIDARE,
raportează o singură dată pe TEST și generează graficele pentru raport.

Pași:
 1. fiecare model optimizat (Optuna) se antrenează pe setul de antrenare;
 2. pe validare: AUPRC + pragul care maximizează F1;
 3. se adaugă un ansamblu (media probabilităților XGBoost + LightGBM + RandomForest);
 4. modelul final = cel mai bun AUPRC pe validare;
 5. toate modelele sunt evaluate pe test cu pragul fixat pe validare (testul nu influențează nicio decizie).
"""
from __future__ import annotations

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, precision_recall_curve,
)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from common import (  # noqa: E402
    FEATURES, FIG_DIR, MODELS_DIR, RESULTS_DIR, SEED, best_f1_threshold, get_splits, metrics_at, save_json,
)

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
import wandb  # noqa: E402

LABELS = {"logreg": "Logistic Regression", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM", "ensemble": "Ansamblu (XGB+LGBM+RF)"}


def load_params(name):
    return json.loads((RESULTS_DIR / f"best_params_{name}.json").read_text())["params"]


def build(name):
    p = load_params(name)
    if name == "xgboost":
        return XGBClassifier(**p, tree_method="hist", eval_metric="aucpr", n_jobs=-1, random_state=SEED)
    if name == "lightgbm":
        return LGBMClassifier(**p, subsample_freq=1, n_jobs=-1, random_state=SEED, verbose=-1)
    if name == "random_forest":
        p = dict(p)
        cw = p.pop("class_weight")
        return RandomForestClassifier(**p, class_weight=None if cw == "none" else cw, n_jobs=-1, random_state=SEED)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=p["C"], class_weight={0: 1, 1: p["pos_class_weight"]}, max_iter=3000))
    raise ValueError(name)


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
    X_train, X_val, X_test = X_train[FEATURES], X_val[FEATURES], X_test[FEATURES]

    val_scores, test_scores, fitted = {}, {}, {}
    for name in ["logreg", "random_forest", "xgboost", "lightgbm"]:
        m = build(name).fit(X_train, y_train)
        fitted[name] = m
        val_scores[name] = m.predict_proba(X_val)[:, 1]
        test_scores[name] = m.predict_proba(X_test)[:, 1]
        print("antrenat", name, flush=True)
    ens = ["xgboost", "lightgbm", "random_forest"]
    val_scores["ensemble"] = np.mean([val_scores[n] for n in ens], axis=0)
    test_scores["ensemble"] = np.mean([test_scores[n] for n in ens], axis=0)

    rows = []
    for name in val_scores:
        thr = best_f1_threshold(y_val, val_scores[name])
        v = metrics_at(y_val, val_scores[name], thr)
        t = metrics_at(y_test, test_scores[name], thr)
        t05 = metrics_at(y_test, test_scores[name], 0.5)
        rows.append({"model": LABELS[name], "key": name, "threshold": thr,
                     **{f"val_{k}": x for k, x in v.items() if k != "threshold"},
                     **{f"test_{k}": x for k, x in t.items() if k != "threshold"},
                     "test_f1_at_0.5": t05["f1"], "test_recall_at_0.5": t05["recall"],
                     "test_precision_at_0.5": t05["precision"]})
    df = pd.DataFrame(rows).sort_values("val_auprc", ascending=False)
    df.to_csv(RESULTS_DIR / "final_results.csv", index=False)
    save_json(df.to_dict(orient="records"), "final_results.json")
    best = df.iloc[0]["key"]
    print(df[["model", "threshold", "val_auprc", "test_auprc", "test_roc_auc", "test_precision",
              "test_recall", "test_f1", "test_mcc", "test_tp", "test_fp", "test_fn"]].to_string(index=False))
    print("Model final (cel mai bun AUPRC pe validare):", LABELS[best])

    run = wandb.init(project="credit-card-fraud", group="final", name="final-evaluation", reinit="finish_previous")
    run.log({"final_table": wandb.Table(dataframe=df)})
    run.summary.update({"best_model": LABELS[best], **{k: v for k, v in df.iloc[0].items() if k.startswith("test_")}})
    run.finish()

    # ---- salvare model final
    joblib.dump({"models": {n: fitted[n] for n in (ens if best == "ensemble" else [best])},
                 "threshold": float(df.iloc[0]["threshold"]), "features": FEATURES}, MODELS_DIR / "final_model.joblib")

    # ---- grafice
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in val_scores:
        PrecisionRecallDisplay.from_predictions(y_test, test_scores[name], ax=ax, name=LABELS[name])
    ax.set_title("Curbe Precision–Recall pe setul de test"); plt.tight_layout()
    plt.savefig(FIG_DIR / "final_pr_curves.png", dpi=120); plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in val_scores:
        RocCurveDisplay.from_predictions(y_test, test_scores[name], ax=ax, name=LABELS[name])
    ax.set_xscale("log"); ax.set_xlim(1e-5, 1); ax.set_title("Curbe ROC pe test (FPR pe scară log)"); plt.tight_layout()
    plt.savefig(FIG_DIR / "final_roc_curves.png", dpi=120); plt.close()

    thr = float(df.iloc[0]["threshold"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, (test_scores[best] >= thr).astype(int), ax=ax,
                                            display_labels=["Legitim", "Fraudă"], cmap="Blues", colorbar=False)
    ax.set_title(f"{LABELS[best]} — test, prag {thr:.3f}"); plt.tight_layout()
    plt.savefig(FIG_DIR / "final_confusion_matrix.png", dpi=120); plt.close()

    p, r, t = precision_recall_curve(y_val, val_scores[best])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, p[:-1], label="Precision"); ax.plot(t, r[:-1], label="Recall")
    ax.axvline(thr, ls="--", c="gray", label=f"prag ales = {thr:.3f}")
    ax.set_xlabel("Prag de decizie"); ax.set_title(f"{LABELS[best]} — compromisul precision/recall (validare)")
    ax.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "final_threshold.png", dpi=120); plt.close()

    # importanța caracteristicilor (SHAP pe XGBoost)
    import shap
    expl = shap.TreeExplainer(fitted["xgboost"])
    sample = X_test.sample(5000, random_state=SEED)
    sv = expl.shap_values(sample)
    plt.figure()
    shap.summary_plot(sv, sample, show=False, max_display=15)
    plt.title("SHAP — XGBoost (5.000 tranzacții din test)"); plt.tight_layout()
    plt.savefig(FIG_DIR / "final_shap_summary.png", dpi=120, bbox_inches="tight"); plt.close()
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    imp.to_csv(RESULTS_DIR / "shap_importance_xgboost.csv", header=["mean_abs_shap"])
    print("Top SHAP:", imp.head(10).round(3).to_dict())


if __name__ == "__main__":
    main()
