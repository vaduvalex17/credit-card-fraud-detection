"""Generează notebooks/01_EDA.ipynb (rulează apoi cu nbconvert --execute)."""
import nbformat as nbf
from common import REPO_URL, ROOT

# Celulă de setup comună: dacă notebook-ul e deschis singur (ex. Google Colab), clonează
# proiectul și intră în folderul notebooks/; apoi descarcă datasetul dacă lipsește.
COLAB_SETUP = f'''import os, sys, subprocess
from pathlib import Path

REPO_URL = "{REPO_URL}"
if not Path("../src/common.py").exists():  # notebook deschis fără restul proiectului (ex. Colab)
    if not Path("credit-card-fraud-detection").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "credit-card-fraud-detection"], check=True)
    os.chdir("credit-card-fraud-detection/notebooks")
if not Path("../data/creditcard.csv").exists():
    subprocess.run([sys.executable, "download_data.py"], cwd="../src", check=True)'''

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 01 — Exploratory Data Analysis (EDA)\n"
       "**Proiect:** Detecția tranzacțiilor frauduloase cu carduri de credit\n\n"
       "Dataset: [Kaggle — mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)"),
    md("**Google Colab:** celula următoare clonează proiectul și descarcă datasetul "
       "(local, în folderul proiectului, nu face nimic)."),
    code(COLAB_SETUP),
    code("import sys; sys.path.insert(0, '../src')\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns\n"
         "from common import load_raw, add_features, FIG_DIR\n"
         "sns.set_theme(style='whitegrid'); pd.set_option('display.max_columns', 40)\n"
         "df = load_raw(); df.shape"),
    md("## 1. Structura datelor"),
    code("df.head()"),
    code("df.info()"),
    code("print('Valori lipsă:', df.isna().sum().sum())\n"
         "print('Rânduri duplicate:', df.duplicated().sum())\n"
         "df.describe().T"),
    md("## 2. Distribuția clasei țintă\n"
       "Setul este extrem de dezechilibrat — de aceea acuratețea nu e o metrică utilă."),
    code("counts = df['Class'].value_counts()\n"
         "print(counts, '\\nProcent fraude: %.4f%%' % (100 * counts[1] / len(df)))\n"
         "fig, ax = plt.subplots(figsize=(5, 4))\n"
         "ax.bar(['Legitim (0)', 'Fraudă (1)'], counts.values, color=['#9aa5b1', '#d64545'])\n"
         "ax.set_yscale('log'); ax.set_ylabel('Număr tranzacții (scară log)')\n"
         "for i, v in enumerate(counts.values): ax.text(i, v * 1.1, f'{v:,}', ha='center')\n"
         "ax.set_title('Distribuția claselor'); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_class_balance.png', dpi=120); plt.show()"),
    md("## 3. Valoarea tranzacției (`Amount`)"),
    code("print(df.groupby('Class')['Amount'].describe())\n"
         "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
         "for c, col in [(0, '#9aa5b1'), (1, '#d64545')]:\n"
         "    axes[0].hist(np.log1p(df.loc[df.Class == c, 'Amount']), bins=60, density=True, alpha=.6, color=col, label=f'Class={c}')\n"
         "axes[0].set_xlabel('log(1 + Amount)'); axes[0].set_title('Distribuția Amount (densitate)'); axes[0].legend()\n"
         "sns.boxplot(data=df, x='Class', y='Amount', ax=axes[1], showfliers=False, palette=['#9aa5b1', '#d64545'], hue='Class', legend=False)\n"
         "axes[1].set_title('Amount pe clasă (fără outlieri)'); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_amount.png', dpi=120); plt.show()"),
    md("Observație: fraudele au mediana mai mică (9,25 vs 22), dar o coadă mai lungă la valori medii; "
       "valoarea maximă a unei fraude este 2.125,87."),
    md("## 4. Timpul (`Time`) și ora din zi"),
    code("d = add_features(df)\n"
         "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
         "axes[0].hist(d.loc[d.Class == 0, 'Time'] / 3600, bins=48, density=True, alpha=.6, color='#9aa5b1', label='Legitim')\n"
         "axes[0].hist(d.loc[d.Class == 1, 'Time'] / 3600, bins=48, density=True, alpha=.6, color='#d64545', label='Fraudă')\n"
         "axes[0].set_xlabel('Ore de la prima tranzacție'); axes[0].legend(); axes[0].set_title('Distribuția în timp')\n"
         "rate = d.groupby('Hour')['Class'].mean() * 100\n"
         "axes[1].bar(rate.index, rate.values, color='#d64545'); axes[1].set_xlabel('Ora din zi')\n"
         "axes[1].set_ylabel('% fraude'); axes[1].set_title('Rata fraudei pe oră'); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_time.png', dpi=120); plt.show()\n"
         "rate.round(3)"),
    md("Observație: tranzacțiile legitime urmează un ciclu zi/noapte clar; fraudele sunt distribuite mai uniform, "
       "deci **rata fraudei crește noaptea** (orele 2–4: 1,7% la ora 2, 1,0% la ora 4, față de ~0,1–0,2% ziua), unde volumul legitim e mic. Caracteristica `Hour` e utilă."),
    md("## 5. Componentele PCA V1–V28\n"
       "Comparăm distribuțiile pe clase și corelația cu ținta."),
    code("corr = df.corr()['Class'].drop('Class').sort_values()\n"
         "fig, ax = plt.subplots(figsize=(12, 4))\n"
         "ax.bar(corr.index, corr.values, color=['#d64545' if abs(v) > .1 else '#9aa5b1' for v in corr.values])\n"
         "ax.set_title('Corelația Pearson a fiecărei caracteristici cu Class'); plt.xticks(rotation=90); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_corr_target.png', dpi=120); plt.show()\n"
         "corr.round(3)"),
    code("top = corr.abs().sort_values(ascending=False).index[:8]\n"
         "fig, axes = plt.subplots(2, 4, figsize=(16, 7))\n"
         "for ax, f in zip(axes.ravel(), top):\n"
         "    for c, col in [(0, '#9aa5b1'), (1, '#d64545')]:\n"
         "        sns.kdeplot(df.loc[df.Class == c, f], ax=ax, fill=True, color=col, label=f'Class={c}', common_norm=False, warn_singular=False)\n"
         "    ax.set_title(f); ax.set_ylabel('')\n"
         "axes[0, 0].legend(); plt.suptitle('Distribuții pe clasă — cele mai discriminante 8 componente'); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_top_features_kde.png', dpi=120); plt.show()"),
    md("Observație: V14, V17, V12, V10, V16, V3 au distribuții foarte diferite pentru fraude — sunt candidații "
       "principali pentru separarea claselor."),
    code("fig, ax = plt.subplots(figsize=(11, 9))\n"
         "sns.heatmap(df.corr(), cmap='coolwarm', center=0, ax=ax, cbar_kws={'shrink': .7})\n"
         "ax.set_title('Matricea de corelație (set complet)'); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_corr_matrix.png', dpi=120); plt.show()"),
    md("Componentele V1–V28 sunt **necorelate între ele** (consecință a PCA); `Amount` și `Time` au corelații "
       "moderate cu unele componente."),
    code("bal = pd.concat([df[df.Class == 1], df[df.Class == 0].sample(len(df[df.Class == 1]) * 5, random_state=42)])\n"
         "fig, ax = plt.subplots(figsize=(11, 9))\n"
         "sns.heatmap(bal.corr(), cmap='coolwarm', center=0, ax=ax, cbar_kws={'shrink': .7})\n"
         "ax.set_title('Corelații pe un eșantion subeșantionat (1:5)'); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_corr_matrix_undersampled.png', dpi=120); plt.show()"),
    md("Pe un eșantion echilibrat, corelațiile componentelor cu ținta devin mult mai vizibile — "
       "în setul complet ele sunt „diluate” de dezechilibru."),
    md("## 6. Proiecție 2D (t-SNE pe un eșantion)"),
    code("from sklearn.manifold import TSNE\n"
         "from sklearn.preprocessing import StandardScaler\n"
         "s = pd.concat([df[df.Class == 1], df[df.Class == 0].sample(3000, random_state=0)])\n"
         "Xs = StandardScaler().fit_transform(s.drop(columns=['Class', 'Time']))\n"
         "emb = TSNE(n_components=2, random_state=0, init='pca', perplexity=30).fit_transform(Xs)\n"
         "fig, ax = plt.subplots(figsize=(7, 6))\n"
         "ax.scatter(emb[s.Class.values == 0, 0], emb[s.Class.values == 0, 1], s=4, c='#9aa5b1', label='Legitim (3000 eșantion)')\n"
         "ax.scatter(emb[s.Class.values == 1, 0], emb[s.Class.values == 1, 1], s=6, c='#d64545', label='Fraudă (492)')\n"
         "ax.legend(); ax.set_title('t-SNE: fraudele formează clustere separabile'); plt.tight_layout()\n"
         "plt.savefig(FIG_DIR / 'eda_tsne.png', dpi=120); plt.show()"),
    md("## 7. Concluzii EDA\n"
       "1. 284.807 tranzacții, 30 caracteristici numerice, fără valori lipsă; 1.081 duplicate → eliminate.\n"
       "2. Dezechilibru extrem: 0,172% fraude → metrică principală **AUPRC**, plus precision/recall/F1; "
       "split **stratificat**; tratarea dezechilibrului prin `class_weight` / `scale_pos_weight` sau SMOTE.\n"
       "3. `Amount` e asimetrică → transformare `log1p`; `Time` → ora din zi (`Hour`), unde rata fraudei variază.\n"
       "4. V14, V17, V12, V10, V16, V3 sunt cele mai discriminante; t-SNE arată că o mare parte din fraude "
       "sunt separabile, deci modelele neliniare (boosting) ar trebui să funcționeze bine.\n"
       "5. Componentele PCA sunt deja centrate și necorelate; scalarea contează doar pentru modelele liniare / MLP."),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "01_EDA.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("scris", out)
