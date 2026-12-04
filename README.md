# Student Academic Performance Prediction (Pass/Fail Classification)

## Problem Statement, Target & Beneficiaries
- **Real-World Problem:** University students often fall into academic probation or failure (`GPA < 2.0`) before advisors can intervene.
- **Prediction Question & Target Column:** Can we predict whether a student will fail (`Fail = 1` where `GPA < 2.0`, vs. `Pass = 0` where `GPA >= 2.0`) using attendance, study habits, and support features?
- **Beneficiaries & Decision Supported:** **Academic advisors and student success units** use these predictions to identify high-risk students early in the semester and prioritize them for tutoring and counseling.

## Dataset Source, Exploration & Preprocessing
- **Data Source:** Publicly available *Student Performance Dataset* (`Student_performance_data _.csv`, Kaggle, 2,392 records, 15 columns).
- **Data Quality & Cleaning:** Verified zero missing values (`isnull().sum() == 0`) and confirmed all numeric variables fall within valid domain bounds (`GPA` in `[0, 4]`, `Absences >= 0`).
- **Leakage Prevention & Splitting:** Removed `StudentID`, `GPA`, and `GradeClass` prior to modeling so the classifier learns purely from behavioral/demographic predictors (12 features). Split into 80% training (`1,913` samples) and 20% stratified test (`479` samples) before fitting `StandardScaler`.
- **How to Run:**
  1. Download `Student_performance_data _.csv` (included in this repository/folder) and open `Student_Performance_Prediction.ipynb` in Google Colab or Jupyter.
  2. Install dependencies: `pip install pandas scikit-learn matplotlib`
  3. Run all cells sequentially from top to bottom.

## Model Selection & Evaluation Results
- **Metric Justification:** **F1-Score** (alongside Precision and Recall for the `Fail` class) is used because missing at-risk students (False Negatives) delays vital academic support, while excessive False Positives waste advising resources.
- **Model Selection:** Candidate models were compared strictly via **5-fold cross-validation** on the training set before touching the test set.
- **Test Set Comparison Against Baseline:**

| Model | Accuracy | Precision (Fail) | Recall (Fail) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Most Frequent)** | 53.24% | 53.24% | 100.00% | 69.48% | 50.00% |
| **Random Forest (Selected)** | **95.20%** | **97.93%** | **92.94%** | **95.37%** | **98.69%** |

- **Honest Error Analysis:** Out of 479 test students, Random Forest misclassified 23 students: **18 False Negatives** (failing students predicted as passing, mostly borderline cases near `GPA ≈ 2.0`) and **5 False Positives**. Feature importance confirms `Absences` is the primary driver, whereas demographic features have minimal predictive weight.

## Limitations & Human-in-the-Loop Decision Authority
- **Limitations:** The dataset reflects a specific student cohort and lacks mid-semester exam scores or qualitative personal/health factors. A 7.06% False Negative rate means some at-risk students will not be flagged by the model alone.
- **Human Decision Authority:** This model acts strictly as an **early-warning decision-support indicator**. Automated decisions must never be taken against students; **all advising, outreach, and academic intervention decisions remain exclusively in the hands of human academic advisors**.
