# DA5401 Assignment 7 — Model Selection with ROC-AUC and Average Precision (AP)

This repository contains my submission for **DA5401 Assignment 7**, where I perform **multi-class model selection** on the **UCI Statlog Landsat (Satellite)** dataset and compare models using:

- Accuracy and Weighted F1-score
- Macro-averaged One-vs-Rest (OvR) **ROC-AUC**
- Macro-averaged **Average Precision (AP)** from Precision–Recall curves

The notebook also includes a brief demonstration of a model with **AUC < 0.5** and explains why this can happen conceptually.

---

## 📂 Repository Contents

- `model_selection_roc_auc_ap.ipynb` — Main notebook with preprocessing, training, ROC/PR analysis, and model selection
- `statlog+landsat+satellite/` — Unzipped dataset folder (contains `sat.trn`, `sat.tst`, `sat.doc`, and `Index`)
- `requirements.txt` — Python dependencies
- `.gitignore` — Ignores checkpoints, venv, caches, and the zipped dataset
- `README.md` — This file

> Note: The zipped dataset file `statlog+landsat+satellite.zip` is intentionally ignored by Git (see `.gitignore`).

---

## 👨‍🎓 Author

- **Name**: Mayank Chandak
- **Roll No.**: ME22B224

---

## 📊 Problem Overview

We evaluate a diverse set of classifiers on the Landsat dataset (36 features; 5 classes after removing class 7) and compare them using threshold-free metrics and PR-based metrics that are more informative under class imbalance.

Models considered include: KNN, Decision Tree, Dummy (prior), Logistic Regression, Gaussian Naive Bayes, SVC (RBF), Random Forest, and XGBoost.

---

## ⚙️ Setup & Usage

### Prerequisites
- Python 3.8+
- pip (or conda)

### Installation Steps

1) Create and activate a virtual environment (recommended):
```bash
python -m venv venv

# macOS/Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

2) Install dependencies:
```bash
pip install -r requirements.txt
```

3) Launch Jupyter and open the notebook:
```bash
jupyter notebook
```
- Open `model_selection_roc_auc_ap.ipynb`
- Ensure the dataset folder `statlog+landsat+satellite/` exists alongside the notebook
- Run cells sequentially

### Alternative: Using Conda
```bash
conda create -n da5401-a7 python=3.10 -y
conda activate da5401-a7
pip install -r requirements.txt
jupyter notebook
```

---

## 📁 File Structure

```
assignment-7-mnm-21/
├── model_selection_roc_auc_ap.ipynb     # Main analysis notebook
├── statlog+landsat+satellite/           # Dataset (unzipped)
│   ├── sat.trn
│   ├── sat.tst
│   ├── sat.doc
│   └── Index
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Ignore rules (incl. zipped dataset)
└── README.md                            # This file
```

---

## 📋 Dependencies

Key packages (see `requirements.txt`):
- `numpy`, `pandas`
- `scikit-learn`
- `matplotlib`
- `xgboost`
- `jupyter`, `ipykernel`

---

## 🔬 Methodology (High-level)

1. Load and concatenate `sat.trn` and `sat.tst`, remove class `7`.
2. Stratified split (train/test) and standardization for scale-sensitive models.
3. Train multiple classifiers (KNN, DecisionTree, Dummy, LogReg, GaussianNB, SVC, RandomForest, XGBoost).
4. Evaluate:
   - Point metrics: **Accuracy**, **Weighted F1**
   - Curves: **OvR ROC** (macro AUC), **OvR PR** (macro AP)
5. Rank and recommend the best overall model.
6. Demonstrate an **AUC < 0.5** scenario by inverting probabilities of a competent model and explain why it occurs.

---

## 🔧 Troubleshooting

1. If `xgboost` import fails, reinstall: `pip install --upgrade xgboost`.
2. If plots are small, increase DPI in `matplotlib` or enlarge figure size.
3. Ensure the dataset folder path matches the notebook (default: `./statlog+landsat+satellite`).

---

## 📚 References

- UCI Statlog (Landsat Satellite) Dataset
- Scikit-learn documentation (metrics, model selection, classifiers)
- XGBoost documentation


