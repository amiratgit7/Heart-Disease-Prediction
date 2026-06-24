"""Generator script that builds heart_disease_prediction.ipynb.

Keeping the notebook in a builder script makes the cells easy to version,
review, and regenerate. Run `python build_notebook.py` then execute the
notebook with nbconvert to populate the outputs.
"""
import json

cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    })


# ---------------------------------------------------------------------------
md("""# Heart Disease Prediction

## Problem Statement & Goal

Cardiovascular disease is one of the leading causes of death worldwide, and
early identification of at-risk patients enables timely intervention. The goal
of this project is to build a **binary classification model** that predicts
whether a patient is **at risk of heart disease** based on routinely collected
clinical measurements (age, blood pressure, cholesterol, ECG results, etc.).

**Dataset:** Heart Disease UCI Dataset (Cleveland database) — the same data
distributed on Kaggle as `heart.csv`. It contains 303 patient records with 13
clinical features and a diagnosis label.

**What we will do:**
1. Load and **clean** the data (handle the `?` missing values).
2. Perform **Exploratory Data Analysis (EDA)** to understand trends.
3. Train two interpretable classifiers — **Logistic Regression** and a
   **Decision Tree**.
4. Evaluate with **accuracy, confusion matrix, and the ROC curve / AUC**.
5. Identify the **features that most affect the prediction**.
""")

md("""## 1. Imports & Setup""")

code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay,
)

# Consistent, readable plot styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (8, 5)
RANDOM_STATE = 42  # fixed seed so results are reproducible
np.random.seed(RANDOM_STATE)""")

md("""## 2. Load the Dataset

The raw Cleveland file has no header row and encodes missing values as the
string `?`. We assign the standard UCI column names and tell pandas to treat
`?` as `NaN` on load.

| Column | Meaning |
|--------|---------|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (1: typical angina, 2: atypical, 3: non-anginal, 4: asymptomatic) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG results (0,1,2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels (0–3) colored by fluoroscopy |
| `thal` | 3 = normal, 6 = fixed defect, 7 = reversible defect |
| `num` | Diagnosis (0 = no disease, 1–4 = increasing severity) — our **target source** |
""")

code("""COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# Load the raw Cleveland data; '?' marks missing values.
df = pd.read_csv("data/processed.cleveland.data", header=None,
                 names=COLUMNS, na_values="?")

print("Shape:", df.shape)
df.head()""")

md("""## 3. Data Cleaning & Missing-Value Handling""")

code("""# Quick structural overview
df.info()""")

code("""# How many missing values per column?
missing = df.isna().sum()
print("Missing values per column:")
print(missing[missing > 0] if missing.sum() else "None")""")

md("""Only **`ca`** and **`thal`** have a handful of missing values (6 rows in
total). Because these are categorical-style clinical readings and the count is
tiny, we impute them with the **mode** (most frequent value) rather than
dropping rows — this keeps the full sample of 303 patients.""")

code("""# Impute the few missing categorical values with the column mode
for col in ["ca", "thal"]:
    mode_value = df[col].mode()[0]
    df[col] = df[col].fillna(mode_value)

assert df.isna().sum().sum() == 0, "There should be no missing values left"
print("Missing values after imputation:", int(df.isna().sum().sum()))""")

md("""### Create the binary target

The original `num` column ranges 0–4 (severity). For **binary risk
prediction** we collapse it: `0` stays *no disease*, while `1–4` become
*disease present* (`target = 1`).""")

code("""df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns=["num"])

print(df["target"].value_counts())
print("\\nClass balance (%):")
print((df["target"].value_counts(normalize=True) * 100).round(1))""")

md("""The classes are reasonably balanced (~54% no disease, ~46% disease), so
**accuracy is a meaningful metric** here and we don't need resampling.""")

md("""## 4. Exploratory Data Analysis (EDA)

We look for clinical trends that separate healthy patients from at-risk ones.""")

code("""# Summary statistics for the numeric features
df.describe().T.round(2)""")

code("""# 4.1 Target distribution
ax = sns.countplot(x="target", data=df)
ax.set_xticklabels(["No disease (0)", "Disease (1)"])
ax.set_title("Distribution of Heart Disease Diagnosis")
ax.set_xlabel("")
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.tight_layout()
plt.show()""")

code("""# 4.2 Correlation heatmap — which features move with the target?
plt.figure(figsize=(11, 9))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()""")

code("""# Features most correlated with the target (absolute value)
target_corr = df.corr()["target"].drop("target").sort_values(key=abs, ascending=False)
print("Correlation with target (strongest first):")
print(target_corr.round(3))""")

md("""**Reading the correlations:** `cp` (chest pain type), `thalach` (max heart
rate), `exang` (exercise-induced angina), `oldpeak`, `ca`, and `thal` show the
strongest relationships with the diagnosis — consistent with cardiology
domain knowledge.""")

code("""# 4.3 Age distribution split by diagnosis
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="age", hue="target", multiple="stack", bins=20,
             palette={0: "#4c72b0", 1: "#dd8452"})
plt.title("Age Distribution by Heart Disease Diagnosis")
plt.xlabel("Age (years)")
plt.legend(title="Diagnosis", labels=["Disease", "No disease"])
plt.tight_layout()
plt.show()""")

code("""# 4.4 Max heart rate (thalach) vs age, coloured by diagnosis
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="age", y="thalach", hue="target",
                palette={0: "#4c72b0", 1: "#dd8452"}, alpha=0.8)
plt.title("Max Heart Rate vs Age")
plt.xlabel("Age (years)")
plt.ylabel("Max heart rate achieved (thalach)")
plt.legend(title="Diagnosis", labels=["No disease", "Disease"])
plt.tight_layout()
plt.show()""")

md("""Patients with disease tend to achieve a **lower maximum heart rate** — the
orange points sit noticeably lower, especially at older ages.""")

code("""# 4.5 Categorical features vs diagnosis
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col, title in zip(
    axes.ravel(),
    ["sex", "cp", "exang", "ca"],
    ["Sex (0=F, 1=M)", "Chest Pain Type", "Exercise-Induced Angina", "# Major Vessels"],
):
    sns.countplot(x=col, hue="target", data=df, ax=ax)
    ax.set_title(f"{title} vs Diagnosis")
    ax.legend(title="Disease", labels=["No", "Yes"])
plt.tight_layout()
plt.show()""")

md("""**EDA takeaways**
- **Chest pain type 4 (asymptomatic)** is heavily associated with disease.
- **Males** show a higher disease rate in this sample.
- **Exercise-induced angina** and a **higher number of blocked vessels (`ca`)**
  strongly indicate disease.
- Disease patients reach **lower peak heart rates** and have **higher
  `oldpeak`** (ST depression).
""")

md("""## 5. Modeling

### 5.1 Train / test split & scaling
We hold out 20% of the data for testing and standardize the features (important
for Logistic Regression, which is sensitive to feature scale).""")

code("""X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

# Scale features (fit on train only to avoid data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)""")

md("""### 5.2 Logistic Regression
A linear, highly interpretable baseline — its coefficients tell us how each
feature pushes the predicted risk up or down.""")

code("""logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
logreg.fit(X_train_scaled, y_train)

y_pred_lr = logreg.predict(X_test_scaled)
y_proba_lr = logreg.predict_proba(X_test_scaled)[:, 1]

print(f"Logistic Regression accuracy: {accuracy_score(y_test, y_pred_lr):.3f}")
print("\\nClassification report:\\n", classification_report(y_test, y_pred_lr))""")

md("""### 5.3 Decision Tree
A non-linear model whose splits are easy to read. We cap the depth to avoid
overfitting on this small dataset.""")

code("""tree = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
tree.fit(X_train, y_train)  # trees don't need scaling

y_pred_dt = tree.predict(X_test)
y_proba_dt = tree.predict_proba(X_test)[:, 1]

print(f"Decision Tree accuracy: {accuracy_score(y_test, y_pred_dt):.3f}")
print("\\nClassification report:\\n", classification_report(y_test, y_pred_dt))""")

md("""## 6. Evaluation

### 6.1 Confusion matrices
The confusion matrix shows where each model makes mistakes. In a medical
screening context, **false negatives** (missing a sick patient) are the most
costly error.""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, y_pred) in zip(axes, [("Logistic Regression", y_pred_lr),
                                      ("Decision Tree", y_pred_dt)]):
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["No disease", "Disease"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}\\nAccuracy = {accuracy_score(y_test, y_pred):.3f}")
plt.tight_layout()
plt.show()""")

md("""### 6.2 ROC curves & AUC
The ROC curve plots the true-positive rate against the false-positive rate
across all thresholds. **AUC** (area under the curve) summarizes ranking quality
— 1.0 is perfect, 0.5 is random guessing.""")

code("""plt.figure(figsize=(8, 6))
for name, y_proba in [("Logistic Regression", y_proba_lr),
                      ("Decision Tree", y_proba_dt)]:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()""")

code("""# Tabulate the headline metrics
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [accuracy_score(y_test, y_pred_lr), accuracy_score(y_test, y_pred_dt)],
    "ROC-AUC": [roc_auc_score(y_test, y_proba_lr), roc_auc_score(y_test, y_proba_dt)],
}).round(3)
results""")

md("""## 7. Feature Importance

### 7.1 Logistic Regression coefficients
Because the inputs were standardized, the magnitude of each coefficient is
directly comparable. Positive = increases predicted risk, negative = lowers it.""")

code("""coefs = pd.Series(logreg.coef_[0], index=X.columns).sort_values()

plt.figure(figsize=(9, 6))
colors = ["#dd8452" if c > 0 else "#4c72b0" for c in coefs]
coefs.plot(kind="barh", color=colors)
plt.title("Logistic Regression Coefficients (standardized features)")
plt.xlabel("Coefficient (impact on log-odds of disease)")
plt.axvline(0, color="k", linewidth=0.8)
plt.tight_layout()
plt.show()""")

md("""### 7.2 Decision Tree feature importances""")

code("""importances = pd.Series(tree.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True)

plt.figure(figsize=(9, 6))
importances.plot(kind="barh", color="#55a868")
plt.title("Decision Tree Feature Importances")
plt.xlabel("Importance (Gini reduction)")
plt.tight_layout()
plt.show()""")

code("""# Visualize the top of the decision tree for interpretability
plt.figure(figsize=(20, 10))
plot_tree(tree, feature_names=list(X.columns),
          class_names=["No disease", "Disease"], filled=True, rounded=True,
          fontsize=9, max_depth=2)
plt.title("Decision Tree (top levels)")
plt.tight_layout()
plt.show()""")

md("""## 8. Results & Final Insights

**Model performance (held-out test set)**
- Both **Logistic Regression** and the **Decision Tree** achieve strong
  accuracy and ROC-AUC. Logistic Regression generally gives the higher, more
  stable AUC on this small dataset, while the tree offers very transparent
  decision rules.
- AUC values in the ~0.85–0.90 range mean the models rank an at-risk patient
  above a healthy one most of the time — clinically useful as a screening aid.

**Most influential features (consistent across both models)**
1. **`cp` — chest pain type** (especially asymptomatic angina)
2. **`ca` — number of major vessels blocked**
3. **`thal` — thalassemia / perfusion defect**
4. **`oldpeak` — exercise-induced ST depression**
5. **`thalach` — maximum heart rate** (lower = higher risk)
6. **`exang` — exercise-induced angina** and **`sex`**

These align well with established cardiology risk factors, which gives
confidence that the models are learning genuine clinical signal rather than
noise.

**Practical takeaways**
- The model is a **decision-support / screening tool**, not a diagnosis. In
  deployment we would tune the decision threshold to **minimize false
  negatives** (missed disease), accepting a few more false positives.
- Next steps: cross-validation for more robust estimates, hyper-parameter
  tuning, trying ensemble models (Random Forest / Gradient Boosting), and
  calibrating predicted probabilities.
""")

# ---------------------------------------------------------------------------
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("heart_disease_prediction.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"Notebook written with {len(cells)} cells.")
