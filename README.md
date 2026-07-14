[Uploading README.md…]()
# Employee Attrition Prediction — README

Data Science Internship Project (Thiranex)

## What this project does
Predicts whether an employee is likely to leave a company (attrition) based on
factors like income, job satisfaction, overtime, tenure, and distance from home.
It trains and compares three ML models (Logistic Regression, Decision Tree,
Random Forest) and explains which factors drive attrition the most.

## Files in this folder

| File | What it is |
|---|---|
| `Employee_Attrition_Prediction_Report.docx` | Full written report — submit this |
| `employee_attrition_prediction.py` | Main script: EDA, preprocessing, model training, evaluation |
| `generate_data.py` | Script that creates the sample dataset (only needed if you want to regenerate it) |
| `HR_Attrition.csv` | The dataset (1,470 employee records, 19 columns) |
| `README.md` | This file |

> Note: `HR_Attrition.csv` is a realistic **synthetic** dataset built to match the
> structure of the well-known IBM HR Analytics Attrition dataset. If Thiranex
> gives you a real dataset later, just replace this CSV with theirs (same
> column names, or rename their columns to match) and rerun the script —
> nothing else needs to change.

## How to run it

### Option A: On your own computer

1. Install Python 3 if you don't have it: https://www.python.org/downloads/
2. Open a terminal / command prompt in the folder containing these files.
3. Install the required libraries (one-time):
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
4. Run the main script:
   ```
   python employee_attrition_prediction.py
   ```
5. Watch the terminal — it prints dataset info, model accuracy/precision/recall,
   and the top attrition drivers.
6. Check the same folder afterward for the generated images:
   - `eda_overview.png` — exploratory charts
   - `roc_comparison.png` — model comparison curve
   - `confusion_matrix.png` — best model's confusion matrix
   - `feature_importance.png` — top factors driving attrition
   - `model_comparison.csv` — table of all model scores

### Option B: Google Colab (no install needed)

1. Go to https://colab.research.google.com and start a new notebook.
2. Upload `HR_Attrition.csv` using the folder icon on the left sidebar.
3. Copy the contents of `employee_attrition_prediction.py` into a code cell.
4. Run the cell (Shift + Enter). Plots will show inline automatically.

## How to regenerate the dataset (optional)
Only needed if you want a fresh/different synthetic dataset:
```
python generate_data.py
```
This overwrites `HR_Attrition.csv` with a new random sample of 1,470 employees.

## Understanding the results
- **Accuracy** — % of predictions that were correct overall.
- **Precision** — of everyone predicted to leave, how many actually left.
- **Recall** — of everyone who actually left, how many the model caught.
- **ROC-AUC** — overall ability to separate "will leave" vs "will stay"
  (0.5 = random guessing, 1.0 = perfect).
- **Feature importance** — which columns the Random Forest relied on most
  when making its predictions (e.g. Monthly Income, Distance From Home).

## If you get stuck
Common issues:
- `ModuleNotFoundError` → you forgot to `pip install` one of the libraries above.
- `FileNotFoundError: HR_Attrition.csv` → make sure the script and the CSV
  are in the same folder, or `cd` into that folder before running.
- Plots don't pop up on screen → that's expected; they're saved as `.png`
  files in the folder instead of shown live.
