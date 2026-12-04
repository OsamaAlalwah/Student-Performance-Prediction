# Student Academic Performance & Early Failure Prediction

## 1. Problem Statement & Stakeholders
* **Real-World Problem:** Universities face significant challenges in identifying students at risk of academic failure (`GPA < 2.0`) early enough in the semester to provide timely support before final exams.
* **Prediction Question & Target Column:** Can we predict whether a student is at risk of academic failure based on behavioral, demographic, and academic support indicators? The binary target column is **`Fail`**, defined as `1` if `GPA < 2.0` (at risk of failing) and `0` if `GPA >= 2.0` (passing).
* **Beneficiaries & Decision Supported:** Academic advisors and student support units use these predictions to prioritize early academic advising, tutoring sessions, and attendance follow-ups for at-risk students.

---

## 2. Data Source & Preprocessing
* **Data Source:** Publicly available *Student Performance Dataset* from **Kaggle** (`Student_performance_data _.csv`), containing **2,392 student records** and **15 original features**.
* **Data Quality & Leakage Prevention:**
  * Checked dataset dimensions (`2,392 rows x 16 columns`), data types, missing values (`0` missing values), and impossible values (`0` invalid GPAs outside `[0, 4.0]` and `0` negative absences).
  * Dropped `StudentID`, `GPA`, and `GradeClass` from the feature matrix `X` to prevent target leakage.
  * Split the dataset into **80% training (`1,913` samples)** and **20% unseen test (`479` samples)** using stratified sampling (`random_state=42`) **before** applying `StandardScaler` exclusively on the training set.

---

## 3. Methodology & Test Set Results
Four classification models were evaluated on the training set using **5-Fold Stratified Cross-Validation** optimizing for **F1-Score** (to balance Precision and Recall in detecting at-risk students):
* **Logistic Regression:** `0.9495` (+/- `0.0123`) — **Selected Model (Highest Validation F1)**
* **Gradient Boosting:** `0.9467` (+/- `0.0134`)
* **Random Forest:** `0.9374` (+/- `0.0063`)
* **Decision Tree:** `0.9183` (+/- `0.0112`)

### Final Evaluation on Unseen Test Set (479 Samples)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Majority Class)** | 53.24% | 53.24% | 100.00% | 69.48% | 50.00% |
| **Logistic Regression (Selected)** | **94.15%** | **96.33%** | **92.55%** | **94.40%** | **99.06%** |

* **Key Comparison:** **Logistic Regression** outperforms the majority-class baseline by **+40.92%** in Accuracy (`94.15%` vs `53.24%`) and **+24.92%** in F1-Score (`94.40%` vs `69.48%`).

### Honest Error Analysis (Test Set)
* **Total Test Students:** `479` | **Correctly Classified:** `451` | **Total Errors:** `28`
* **True Positives (`236`):** At-risk failing students accurately flagged for support.
* **True Negatives (`215`):** Passing students accurately cleared without unnecessary intervention.
* **False Negatives (`19` — `7.45%` of actual failing students):** Failing students missed by the model, mostly borderline cases with GPAs just below `2.0`.
* **False Positives (`9` — `4.02%` of actual passing students):** Passing students falsely flagged due to high absences despite strong exam recovery.

---

## 4. Limitations & Human-in-the-Loop Decision Authority
* **Model Limitations:** The dataset lacks mid-semester quiz scores, assignment grades, and personal/health context, leading to classification errors for borderline students near the `2.0` GPA threshold. Additionally, patterns learned from this specific cohort may not generalize across different academic programs without recalibration.
* **Human-in-the-Loop:** This model is strictly an **advisory decision-support tool**. **All final academic decisions, warnings, and intervention plans remain entirely in the hands of human academic advisors**, who must review each student's full context before taking action.

---

## 5. How to Run & Obtain Data
1. **Requirements:** Python 3.8+ with `pandas`, `numpy`, `matplotlib`, and `scikit-learn`.
2. **Dataset:** Ensure `Student_performance_data _.csv` (downloaded from Kaggle's *Student Performance Dataset*) is placed in the same root directory as the notebook.
3. **Execution:** Open `Student_Performance_Prediction.ipynb` in Google Colab or Jupyter Notebook and select **Runtime > Run all** to reproduce all preprocessing, validation, evaluation metrics, and plots.