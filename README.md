# Detecția tranzacțiilor frauduloase cu carduri de credit (Credit Card Fraud Detection)

Proiect la disciplina **Învățare automată**.
Dataset: [Kaggle — mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284.807 tranzacții, 492 fraude, 30 caracteristici: `Time`, `V1`–`V28` (PCA), `Amount`; țintă `Class`).

## Structură

```
data/                 creditcard.csv (descărcat de src/download_data.py)
notebooks/01_EDA.ipynb  analiza exploratorie (executat, cu grafice)
src/common.py         încărcare date, feature engineering, split 60/20/20, metrici
src/train_v1.py       V1: modele de bază + strategii de dezechilibru (CV 5-fold)
src/tune.py           V2: Optuna + Weights & Biases, optimizare AUPRC prin CV
src/final.py          reantrenare cu hiperparametrii optimi, prag pe validare, evaluare pe test, grafice, SHAP
results/              tabele JSON/CSV cu toate rezultatele
reports/figures/      toate graficele (EDA + finale)
models/final_model.joblib  modelul final + pragul de decizie
wandb/                rulările Weights & Biases (offline)
```

## Rulare

```bash
uv venv .venv -p 3.12 && uv pip install -p .venv/bin/python -r requirements.txt
cd src
../.venv/bin/python download_data.py     # descarcă și verifică datasetul (sha256)
../.venv/bin/python train_v1.py          # V1 — baseline
../.venv/bin/python tune.py              # V2 — tuning (≈ 30–60 min pe 16 nuclee)
../.venv/bin/python final.py             # evaluare finală pe test + grafice
```

### Weights & Biases
Implicit rulările sunt salvate **offline** în `src/wandb/`. Pentru dashboard online:

```bash
../.venv/bin/wandb login
../.venv/bin/wandb sync wandb/offline-run-*     # urcă rulările deja făcute
# sau rulează direct online:
WANDB_MODE=online ../.venv/bin/python tune.py
```

### Folosirea modelului final
```python
import joblib, numpy as np, pandas as pd
from common import add_features
art = joblib.load("models/final_model.joblib")
X = add_features(df)[art["features"]]
proba = np.mean([m.predict_proba(X)[:, 1] for m in art["models"].values()], axis=0)
alerta = proba >= art["threshold"]
```
