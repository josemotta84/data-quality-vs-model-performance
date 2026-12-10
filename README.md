# Data quality vs. model performance

> The same heart-disease classification task run twice, on a clean dataset and on a messy one, to measure what missing values and outliers cost a model and how much tuning wins back.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josemotta84/data-quality-vs-model-performance/blob/main/Entrega_guia_2_ML.ipynb)

![Train vs. test F1 for decision trees at increasing regularization, on the messy dataset](images/regularization-train-vs-test-f1.png)

## The problem

Textbook datasets are clean; real ones are not. This project asks how much of a model's performance comes from the data rather than the algorithm, by predicting heart disease on two versions of the same clinical problem.

## Approach

| | Clean notebook | Messy notebook |
|---|---|---|
| File | `Entrega_guia_2_ML.ipynb` | `segunda_entrega_ml_ipynb.ipynb` |
| Data | `heart.csv`, 1,025 rows, 14 columns, no missing values | `heart_disease_uci.csv`, 920 rows from four hospitals, heavy missingness (`ca` 66%, `thal` 53%, `slope` 34%) |
| Preparation | Standard scaling | Imputation, IQR outlier analysis, three scalers compared |
| Feature selection | SelectKBest + RFE, kept the 9 features both agreed on | Several filter and wrapper methods plus a stability check, kept 7 |
| Models | Decision tree, SVM (linear and RBF), GridSearchCV | Decision tree baseline, manual tuning, GridSearchCV over 1,400 combinations |

## Results

**Clean data (test set):**

| Model | F1 |
|---|---|
| Decision tree (`max_depth=4`) | 0.848 |
| SVM, linear kernel | 0.846 |
| SVM, RBF kernel | 0.919 |
| SVM, RBF, GridSearchCV (`C=100`, `gamma=1`) | 0.986 |
| SVM, RBF, without scaling | 0.724 |

**Messy data (test set):**

| Decision tree | Train F1 | Test F1 | Train-test gap |
|---|---|---|---|
| No constraints (depth 18, 331 nodes) | 0.894 | 0.826 | 0.068 |
| Manually tuned (depth 10, 101 nodes) | 0.857 | 0.827 | 0.030 |
| GridSearchCV (depth 10, 75 nodes) | 0.786 | **0.787** | ~0 |

On messy data, a fully unconstrained tree memorises the training set: in the regularization comparison above it scores train F1 1.000 against test F1 0.775. Regularization closes that gap almost entirely. GridSearchCV gave up some test F1 for a model that generalises evenly, with a tree a quarter of the original size. On clean data the models do well with little effort, and scaling alone moved the SVM from 0.72 to 0.92 F1.

## What I'd do differently

- **Deduplicate before splitting.** The 1,025-row version of the clean dataset is widely reported to contain only about 300 unique patients repeated. Duplicates on both sides of the train/test split would let the model see test rows during training, which likely explains the near-perfect 0.986 F1 after tuning.
- **Use cross-validated scores as the headline.** A single 80/20 split on fewer than 1,000 patients is noisy; the messy notebook's CV F1 numbers are the more trustworthy comparison.
- **Weigh recall explicitly.** For a screening problem a missed diagnosis costs more than a false alarm, so the tuning objective should reflect that instead of plain F1.

## Run it

The datasets are not included. Download them from Kaggle: the clean [`heart.csv`](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) and the messy [`heart_disease_uci.csv`](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data), both derived from the UCI Heart Disease data. Then update the `read_csv` paths in each notebook.

```bash
git clone https://github.com/josemotta84/data-quality-vs-model-performance.git
cd data-quality-vs-model-performance
pip install -r requirements.txt
jupyter notebook
```

The notebook narrative is in Spanish; code, charts and outputs are left as originally run.

## Stack

Python · pandas · scikit-learn · SciPy · matplotlib · seaborn

## Credits

Group project for the MSc in Data Science at Universidad EAN, with Miguel Alejandro Díaz Cely and Emily Del Carmen Tench Pérez. Data: UCI Machine Learning Repository, Heart Disease dataset (Janosi, Steinbrunn, Pfisterer and Detrano, 1988).

---
MIT License · [Jose Motta](https://github.com/josemotta84)
