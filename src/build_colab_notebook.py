"""Generează notebooks/00_Colab_proiect_complet.ipynb — rulează tot proiectul în Google Colab
(sau local): setup → V1 → V2 (tuning) → evaluare finală → grafice → descărcare rezultate."""
import nbformat as nbf

from common import REPO_URL, ROOT

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Detecția fraudelor cu carduri de credit — tot proiectul în Google Colab\n\n"
       "Rulează celulele în ordine (**Runtime → Run all**). Nu e nevoie de GPU.\n\n"
       "| Pas | Ce face |\n|---|---|\n"
       "| 0. Setup | clonează proiectul de pe GitHub, instalează pachetele lipsă, descarcă datasetul (144 MB) |\n"
       "| 1. V1 | modele de bază + strategii pentru dezechilibru (`src/train_v1.py`) |\n"
       "| 2. V2 | optimizarea hiperparametrilor cu Optuna + W&B (`src/tune.py`) |\n"
       "| 3. Final | reantrenare, prag pe validare, evaluare pe test, grafice, SHAP (`src/final.py`) |\n\n"
       "Analiza exploratorie este în `notebooks/01_EDA.ipynb` (are propriul buton *Open in Colab* în README).\n\n"
       "### Alege modul de rulare\n"
       "Colab gratuit are doar 2 nuclee CPU, iar tuning-ul complet a durat ~1 oră pe 16 nuclee.\n"
       "* `\"rapid\"` — sare peste tuning și folosește hiperparametrii optimi deja găsiți "
       "(`results/best_params_*.json`). Reproduce rezultatele finale din raport. **~20 min.**\n"
       "* `\"redus\"` — tuning cu puține trial-uri (demonstrativ; rezultate puțin mai slabe). **~1 oră.**\n"
       "* `\"complet\"` — tuning cu numărul de trial-uri din proiect (**4–6 ore** în Colab; sesiunea gratuită se poate deconecta)."),
    code('MOD = "rapid"          # "rapid" | "redus" | "complet"\n'
         "WANDB_ONLINE = False   # True = trimite rulările în contul tău Weights & Biases (cere API key)"),
    md("## 0. Setup"),
    code(f'''import os, sys, subprocess
from pathlib import Path

REPO_URL = "{REPO_URL}"
if Path("../src/common.py").exists():      # rulat local din notebooks/
    root = Path("..")
elif Path("src/common.py").exists():       # rulat din rădăcina proiectului
    root = Path(".")
else:                                      # Colab: clonează proiectul
    if not Path("credit-card-fraud-detection").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "credit-card-fraud-detection"], check=True)
    root = Path("credit-card-fraud-detection")
os.chdir(root.resolve() / "src")
print("Proiect pregătit în:", root.resolve().name)


def run(*args):
    """Rulează `python -u <args>` și afișează output-ul pe măsură ce apare; se oprește la eroare."""
    p = subprocess.Popen([sys.executable, "-u", *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"Comanda a eșuat (cod {{p.returncode}}): python {{' '.join(map(str, args))}}")'''),
    code("# în Colab instalează pachetele care lipsesc (pandas, numpy, scikit-learn, matplotlib sunt preinstalate);\n"
         "# local se presupune mediul din requirements.txt\n"
         "if 'google.colab' in sys.modules:\n"
         "    run('-m', 'pip', 'install', '-q', 'optuna>=3.5', 'wandb>=0.19.10', 'imbalanced-learn>=0.12',\n"
         "        'shap>=0.44', 'xgboost>=2.0', 'lightgbm>=4.0', 'seaborn>=0.13', 'joblib')\n"
         "run('download_data.py')"),
    code('if WANDB_ONLINE:\n'
         '    import wandb\n'
         '    wandb.login()\n'
         '    os.environ["WANDB_MODE"] = "online"\n'
         'else:\n'
         '    os.environ["WANDB_MODE"] = "offline"   # rulările se salvează în src/wandb/\n'
         'print("W&B:", os.environ["WANDB_MODE"])'),
    md("## 1. V1 — modele de bază\n"
       "5-fold Stratified CV pe antrenare (AUPRC) + metrici pe validare la pragul 0.5."),
    code("run('train_v1.py')"),
    code("import pandas as pd\n"
         "pd.set_option('display.max_columns', 40)\n"
         "pd.read_csv('../results/v1_results.csv')[['model', 'cv_auprc_mean', 'cv_auprc_std', 'val_auprc', "
         "'val_precision', 'val_recall', 'val_f1', 'seconds']].round(4)"),
    md("## 2. V2 — optimizarea hiperparametrilor (Optuna + W&B)\n"
       "Obiectiv: AUPRC medie prin CV pe setul de antrenare. În modul `rapid` se folosesc rezultatele salvate."),
    code('TRIALS_REDUS = {"xgboost": 10, "lightgbm": 10, "random_forest": 3, "logreg": 10}\n'
         'if MOD == "rapid":\n'
         '    print("Mod rapid: folosesc hiperparametrii optimi deja găsiți (results/best_params_*.json).")\n'
         'else:\n'
         '    for model in TRIALS_REDUS:\n'
         '        n = TRIALS_REDUS[model] if MOD == "redus" else None\n'
         '        run("tune.py", model, *([n] if n else []))'),
    code("import json\n"
         "pd.DataFrame([json.loads(p.read_text()) for p in sorted(Path('../results').glob('best_params_*.json'))])"
         "[['model', 'best_cv_auprc', 'best_cv_std', 'n_trials', 'cv_folds', 'params']]"),
    md("## 3. Evaluarea finală pe setul de test"),
    code("run('final.py')"),
    code("cols = ['model', 'threshold', 'val_auprc', 'test_auprc', 'test_roc_auc', 'test_precision', "
         "'test_recall', 'test_f1', 'test_mcc', 'test_tp', 'test_fp', 'test_fn']\n"
         "pd.read_csv('../results/final_results.csv')[cols].round(4)"),
    md("## 4. Grafice"),
    code("from IPython.display import Image, display\n"
         "for f in ['final_pr_curves', 'final_roc_curves', 'final_confusion_matrix', 'final_threshold', "
         "'final_shap_summary']:\n"
         "    print(f); display(Image(filename=f'../reports/figures/{f}.png', width=650))"),
    md("## 5. Descarcă rezultatele\n"
       "Arhiva conține `results/`, `reports/figures/` și `models/final_model.joblib`."),
    code("import zipfile\n"
         "arch = Path('../rezultate_fraud.zip').resolve()\n"
         "with zipfile.ZipFile(arch, 'w', zipfile.ZIP_DEFLATED) as z:\n"
         "    for d in ['results', 'reports/figures', 'models']:\n"
         "        for f in sorted(Path('..', d).rglob('*')):\n"
         "            if f.is_file():\n"
         "                z.write(f, f.relative_to('..'))\n"
         "print(arch.name, f'{arch.stat().st_size / 1e6:.1f} MB')\n"
         "if 'google.colab' in sys.modules:\n"
         "    from google.colab import files\n"
         "    files.download(arch)"),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "00_Colab_proiect_complet.ipynb"
nbf.write(nb, out)
print("scris", out)
