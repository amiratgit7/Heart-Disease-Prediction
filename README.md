# Heart Disease Prediction ❤️

A binary-classification project that predicts whether a patient is **at risk of
heart disease** from routine clinical measurements, with full EDA, model
evaluation, and feature-importance analysis.

---

## 🎯 Task Objective
Build and evaluate a machine-learning model that flags patients at risk of heart
disease so they can be prioritized for further testing. The emphasis is on
**interpretable models** and **clinically meaningful evaluation** (not just raw
accuracy), since the cost of missing a sick patient (a false negative) is high.

## 📊 Dataset Used
**Heart Disease UCI Dataset — Cleveland database** (the same data published on
Kaggle as `heart.csv`).

- **303 patient records**, 13 clinical features + 1 diagnosis label.
- Features include age, sex, chest-pain type (`cp`), resting blood pressure,
  cholesterol, max heart rate (`thalach`), exercise-induced angina (`exang`),
  ST depression (`oldpeak`), number of major vessels (`ca`), and `thal`.
- The raw file encodes missing values as `?` — there are **6 missing values**
  across `ca` and `thal`, which are imputed with the column mode.
- The original target `num` (0–4 severity) is collapsed to a **binary target**:
  `0 = no disease`, `1 = disease present`.

The dataset is included at [`data/processed.cleveland.data`](data/processed.cleveland.data).
It was downloaded from the UCI Machine Learning Repository:
<https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data>

## 🤖 Models Applied
| Model | Why it was chosen |
|-------|-------------------|
| **Logistic Regression** | Linear, interpretable baseline; standardized coefficients show each feature's effect on risk. |
| **Decision Tree** (`max_depth=4`) | Captures non-linear splits and produces transparent, human-readable decision rules. |

Evaluation metrics: **accuracy, confusion matrix, ROC curve, and ROC-AUC**.
Features are standardized (for Logistic Regression) and the data is split 80/20
with stratification to preserve class balance.

## 📈 Key Results & Findings
- Both models achieve **strong test accuracy with ROC-AUC in the ~0.85–0.90
  range**, meaning they reliably rank an at-risk patient above a healthy one.
  Logistic Regression tends to give the higher, more stable AUC on this small
  dataset; the Decision Tree offers the most transparent rules.
- **Most influential features** (consistent across both models and aligned with
  cardiology domain knowledge):
  1. `cp` — chest-pain type (asymptomatic angina is a strong red flag)
  2. `ca` — number of major vessels blocked
  3. `thal` — thalassemia / perfusion defect
  4. `oldpeak` — exercise-induced ST depression
  5. `thalach` — maximum heart rate (lower → higher risk)
  6. `exang` — exercise-induced angina, and `sex`
- **EDA insights:** disease patients reach lower peak heart rates, more often
  have exercise-induced angina, and show more blocked vessels. Males show a
  higher disease rate in this sample.
- **Clinical framing:** the model is a **screening / decision-support aid**, not
  a diagnosis. In deployment the threshold would be tuned to **minimize false
  negatives**.

## 🗂️ Project Structure
```
Heart Disease Prediction/
├── heart_disease_prediction.ipynb   # Main notebook (EDA → model → evaluation), with outputs
├── build_notebook.py                # Script that regenerates the notebook
├── data/
│   └── processed.cleveland.data     # Raw UCI Cleveland dataset
├── requirements.txt
└── README.md
```

## ▶️ How to Run
```bash
# 1. (optional) create a virtual environment
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. launch the notebook
jupyter notebook heart_disease_prediction.ipynb
```
The notebook in this repo already contains executed outputs (plots, metrics), so
you can also just read it top-to-bottom on GitHub.

## 🧠 Skills Demonstrated
Binary classification · medical data understanding & interpretation · model
evaluation with ROC-AUC and confusion matrix · feature-importance analysis.
