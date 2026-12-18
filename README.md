# Credit Card Fraud Detection

DIO course project: a reproducible notebook that explores, trains, compares, tunes, and explains models for detecting fraudulent credit card transactions.

## Problem

Fraud is rare in this dataset: about 0.17% of transactions are fraudulent. A model can achieve nearly 100% accuracy by predicting every transaction as legitimate, while missing all fraud. For that reason, this project focuses on precision, recall, and F1 for the fraud class (`Class = 1`), and uses the precision-recall curve alongside ROC-AUC.

## Dataset

The notebook reads the CSV directly from the source URL:

<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>

The dataset is not included in this repository. `Class` is the target (`1` = fraud, `0` = legitimate); `V1`–`V28` are PCA-transformed features.

## Data preparation

- Created `Amount_log` with `numpy.log1p` and used it instead of the original `Amount`.
- Kept `Class` as the target and used the remaining columns as model features.
- Split the data into 80% training and 20% test sets with `stratify=y`, preserving the rare-class proportion.
- Fit `StandardScaler` on training data only, then applied it to the test set to prevent leakage.

## Model comparison

The following results are from the held-out test set using each model's default 0.5 decision threshold:

| Model | Fraud precision | Fraud recall | Fraud F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0603 | 0.9184 | 0.1131 | 0.9711 | 0.7113 |
| XGBoost | 0.4236 | 0.8776 | 0.5714 | 0.9799 | 0.8090 |
| Random Forest | 0.9059 | 0.7857 | 0.8415 | 0.9573 | 0.8630 |

Random Forest had the highest precision, F1, and average precision in this run. XGBoost had the highest ROC-AUC, while Logistic Regression found the most fraud but produced many false alarms. Accuracy alone would hide these differences.

## Threshold tuning

A `Pipeline` combines `StandardScaler` and a class-weighted Random Forest. `GridSearchCV` selects the model by 3-fold cross-validated recall. The best parameters were `max_depth=6` and `n_estimators=50`, with mean validation recall of 0.853.

| Threshold | Fraud precision | Fraud recall | Fraud F1 |
|---:|---:|---:|---:|
| 0.5 | 0.3258 | 0.8878 | 0.4767 |
| 0.3 | 0.0937 | 0.8980 | 0.1697 |

The notebook uses 0.3 to follow the challenge's recall-focused experiment. It found one additional fraud among 98 test frauds, while sharply reducing precision and increasing the number of transactions flagged for review. A lower threshold is not automatically better; a production threshold should reflect the cost of missed fraud and the review team's capacity.

## Explainability

The notebook includes a Random Forest feature-importance table, a SHAP beeswarm plot for global patterns, and a SHAP waterfall plot for one confirmed fraud in the test set. In this run, impurity-based feature importance ranked `V14`, `V10`, `V17`, `V4`, and `V3` highest. The displayed example (row 77348) received an estimated fraud probability of 0.999; the waterfall shows how its feature values moved the model output toward or away from `Class = 1`.

## Changes from the lesson workflow

- Compared Logistic Regression, Random Forest, and XGBoost using fraud-class precision, recall, F1, ROC-AUC, and average precision.
- Applied class balancing to Logistic Regression and Random Forest, and `scale_pos_weight` to XGBoost.
- Added stratified splitting and train-only scaling to reduce leakage.
- Tuned a Random Forest in a `Pipeline` with `GridSearchCV` scored by recall.
- Compared the 0.5 and 0.3 decision thresholds and added global and local SHAP explanations.

## Run the notebook

Use Python 3.11 or newer. From this folder, install the notebook dependencies:

```bash
python -m pip install numpy pandas scikit-learn matplotlib xgboost shap ipykernel
```

Open [anomaly_detection.ipynb](./anomaly_detection.ipynb), select the Python environment where these packages are installed, and run all cells from top to bottom. The notebook fetches the dataset from the URL above; no CSV needs to be downloaded or committed. Tables and plots are saved as notebook outputs.

## Repository contents

- `anomaly_detection.ipynb` — complete analysis and saved results.
- `README.md` — project description, methodology, results, and run instructions.
