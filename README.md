<div align="center">

<img src="assets/hero_banner.png" alt="The Forest Within Banner" width="100%"/>

# The Forest Within
### *Clinical Diabetes Risk Prediction — Powered by Random Forest Ensembles*

[![Python](https://img.shields.io/badge/Python-3.10%2B-0F766E?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-0284C7?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![RF ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.8118-0F766E?style=for-the-badge)](#model-benchmarking-decision-tree-vs-random-forest)
[![RF Accuracy](https://img.shields.io/badge/Accuracy-75.97%25-DC2626?style=for-the-badge)](#model-benchmarking-decision-tree-vs-random-forest)

*Harnessing 100 bootstrap-aggregated Decision Trees to improve clinical diabetes recall over a single tree, while auditing hidden zero-value anomalies.*

</div>

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Ensemble Bagging Architecture](#ensemble-bagging-architecture)
- [Dataset Description & Hidden Zero Audit](#dataset-description--hidden-zero-audit)
- [Model Benchmarking: Decision Tree vs. Random Forest](#model-benchmarking-decision-tree-vs-random-forest)
- [Actual Results, Feature Importance & ROC Curves](#actual-results-feature-importance--roc-curves)
- [Installation & Execution](#installation--execution)
- [Key Findings, Limitations & Future Work](#key-findings-limitations--future-work)

---

## Project Overview & Objectives

Medical tabular datasets are noisy, imbalanced, and prone to overfitting when modeled with a single Decision Tree. **The Forest Within** ([`notebooks/random_forest_diabetes.ipynb`](notebooks/random_forest_diabetes.ipynb)):

1. Audits the **Pima Indians Diabetes** clinical dataset (`768` patients, `8` clinical predictors) and exposes biologically impossible zero entries masquerading as valid numbers.
2. Trains a 100-tree **Random Forest Classifier** and extracts Mean Decrease in Impurity (MDI) feature rankings.
3. Benchmarks the ensemble directly against a single pruned **Decision Tree (`max_depth = 3`)** on the exact same stratified split.
4. Tests a leakage-free **zero-imputation `Pipeline`** and reports its impact transparently.

---

## Ensemble Bagging Architecture

```mermaid
flowchart LR
    A["Pima Diabetes Data<br/>(614 Train Patients)"] --> B1["Bootstrap Sample 1<br/>+ Random Feature Subset"]
    A --> B2["Bootstrap Sample 2<br/>+ Random Feature Subset"]
    A --> B3["Bootstrap Sample 100<br/>+ Random Feature Subset"]
    B1 --> T1["Tree 1"]
    B2 --> T2["Tree 2"]
    B3 --> T3["Tree 100"]
    T1 --> V["Majority Vote /<br/>Averaged Probability"]
    T2 --> V
    T3 --> V
    V --> O["Test Evaluation (n=154)<br/>Acc: 75.97% | AUC: 0.8118"]

    style A fill:#042F2E,color:#fff,stroke:#14B8A6
    style V fill:#0F766E,color:#fff,stroke:#042F2E
    style O fill:#0284C7,color:#fff,stroke:#042F2E
```

---

## Dataset Description & Hidden Zero Audit

* **Original Source:** National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) / UCI ML Repository (`jbrownlee/Datasets` public CSV loaded dynamically by the notebook — not redistributed).
* **Size & Class Balance:** **768 patients** × **8 features** (`500` No Diabetes = `65.1%`, `268` Diabetes = `34.9%`).
* **Hidden Missingness Audit:** Although `isnull().sum()` returns `0`, five physiological measurements encode missing lab tests as `0`:
  * `Insulin`: **374** zeros (`48.70%`)
  * `SkinThickness`: **227** zeros (`29.56%`)
  * `BloodPressure`: **35** zeros (`4.56%`)
  * `BMI`: **11** zeros (`1.43%`)
  * `Glucose`: **5** zeros (`0.65%`)

<div align="center">
  <img src="assets/diabetes_eda_zeros.png" alt="Diabetes EDA and Zero Value Audit" width="96%"/>
  <br/><sub><i>Figure 1: Target class imbalance (left), medically implausible zero percentages (center), and shifted plasma glucose distributions by diabetes outcome (right).</i></sub>
</div>

---

## Model Benchmarking: Decision Tree vs. Random Forest

Evaluated on an **80/20 stratified split** (`614` train / `154` test: `100` No Diabetes, `54` Diabetes, `random_state = 42`):

| Model | Accuracy | Precision (Diabetes) | Recall (Diabetes) | F1-Score (Diabetes) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree (`max_depth = 3`)** | `0.6948` | `0.6667` | `0.2593` | `0.3733` | `0.7881` |
| **Random Forest (`n_estimators = 100`)** | **`0.7597`** | **`0.6809`** | **`0.5926`** | **`0.6337`** | **`0.8118`** |
| **Random Forest (`Zero-Imputed Pipeline`)** | `0.7273` | `0.6250` | `0.5556` | `0.5882` | `0.8039` |

>**Honest Experiment Insight:** Replacing `0`s with training-set medians slightly lowered test accuracy (`72.73%` vs. `75.97%`) and ROC-AUC (`0.8039` vs. `0.8118`), indicating that missing lab values (especially `Insulin = 0` in nearly half the cohort) carry non-random signal rather than being missing completely at random.

---

## Actual Results, Feature Importance & ROC Curves

* **Top Clinical Predictors (MDI Importance):** `Glucose` (**0.2760**), `BMI` (**0.1595**), `Age` (**0.1272**), `DiabetesPedigreeFunction` (**0.1267**), `BloodPressure` (`0.0856`), `Pregnancies` (`0.0845`), `Insulin` (`0.0724`), `SkinThickness` (`0.0680`).

<div align="center">
  <img src="assets/confusion_matrix_and_importance.png" alt="Confusion Matrix and Feature Importance" width="94%"/>
  <br/><sub><i>Figure 2: Random Forest confusion matrix (<code>[[85, 15], [22, 32]]</code>) and Gini feature importance ranking.</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/rf_vs_dt_comparison.png" alt="Random Forest vs Decision Tree Comparison" width="94%"/>
  <br/><sub><i>Figure 3: Multi-metric comparison and ROC curves — Random Forest more than doubles diabetes recall compared to the depth-3 Decision Tree (<code>59.3%</code> vs. <code>25.9%</code>).</i></sub>
</div>

---

## Installation & Execution

```bash
git clone https://github.com/Hadjerkhaw/the-forest-within.git
cd the-forest-within
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/random_forest_diabetes.ipynb
```

---

## Key Findings, Limitations & Future Work

* **Key Findings:** Averaging 100 decorrelated trees lifts diabetes recall from `25.93%` (single depth-3 Decision Tree) to `59.26%` and boosts F1-score from `0.3733` to `0.6337`.
* **Limitations:** A `59.3%` positive-class recall still leaves `22` of `54` diabetic patients undetected at the default `0.50` probability threshold; additionally, results are measured on a single 154-patient holdout split.
* **Future Improvements:** Add binary missingness-indicator columns (`Insulin_missing`, `SkinThickness_missing`) alongside median imputation, tune decision thresholds for clinical recall, and benchmark `class_weight="balanced"` with Stratified K-Fold CV.
