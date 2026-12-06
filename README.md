# Customer Churn Prediction and Retention Analysis

## Project Overview
An end-to-end supervised machine learning project to identify customers likely to churn from a telecommunications service, compare classification models honestly, and demonstrate live predictions through a lightweight web interface.

**Domain:** Telecommunications  
**Problem Type:** Binary Classification (`Churn`: Yes / No)  
**Dataset:** IBM Telco Customer Churn Dataset (7,043 customers, 21 features)

---

## Project Structure
```text
Customer_churn_production/
├── Data/
│   ├── sample/
│   │   └── demo_customers.csv                       # 15 fictional demo profiles (tracked)
│   ├── raw/                                         # Original IBM CSV (excluded via .gitignore)
│   └── processed/                                   # Cleaned full CSV (excluded via .gitignore)
├── Notebook/
│   ├── 01_data_cleaning_and_eda.ipynb               # Data cleaning, 80/20 split & EDA
│   ├── 02_feature_engineering_and_pipeline.ipynb    # Derived features & ColumnTransformer
│   ├── 03_model_training_and_tuning.ipynb           # 5-fold CV, tuning, threshold & saving
│   ├── 04_evaluation_and_insights.ipynb             # Test evaluation, importance & recommendations
│   ├── 05_prediction_and_validation.ipynb           # Live inference & 7 validation checks
│   └── code.ipynb                                   # Complete end-to-end combined notebook
├── models/
│   ├── churn_pipeline.joblib                        # Saved sklearn Pipeline (Gradient Boosting)
│   ├── model_metadata.json                          # Hyperparameters, threshold & metrics
│   └── optimal_threshold.txt                        # Optimised decision threshold (0.297)
├── reports/
│   ├── figures/                                     # 9 saved EDA & evaluation plots
│   ├── cv_model_comparison.csv                      # 5-fold CV model comparison
│   ├── dashboard_metrics.json                       # Aggregate test metrics across thresholds 0.100–0.800
│   ├── model_feature_importance.csv                 # Gradient Boosting internal importance
│   └── permutation_importance.csv                   # Test-set permutation importance
├── frontend/
│   └── index.html                                   # 3-tab HTML/CSS/JS UI
├── app.py                                           # Built-in Python HTTP server (http://127.0.0.1:8501)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Workflow A — Run the Existing Application (No Dataset Download or Retraining Required)

This repository is self-contained for running the interactive prediction & model comparison web app using the saved `models/churn_pipeline.joblib` and aggregate reports.

```powershell
# 1. Clone the repository
git clone <YOUR_GITHUB_REPO_URL>
cd Customer_churn_production

# 2. Create and activate a Python virtual environment
python -m venv churn-ml-env
.\churn-ml-env\Scripts\Activate.ps1    # Windows PowerShell
# source churn-ml-env/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the web application
python app.py
```

Open **`http://127.0.0.1:8501`** in your browser.

### Backend API Endpoints (`app.py`)
- `GET /` — Serves `frontend/index.html`
- `GET /api/dashboard` — Returns model metadata, 5-fold CV comparison, tuning gains, permutation importance, and precomputed aggregate threshold metrics (`reports/dashboard_metrics.json`)
- `GET /api/random-demo-customer` — Returns a random fictional customer profile from `Data/sample/demo_customers.csv` (no ground-truth churn label)
- `POST /api/predict` — Applies identical feature engineering (`ServiceCount`, `AutomaticPayment`, `TenureGroup`, `AvgMonthlySpend`) and returns churn probability from `models/churn_pipeline.joblib`
- `GET /figures/<filename>.png` — Serves saved analytical & evaluation charts from `reports/figures/`

---

## Workflow B — Reproduce Model Training From Scratch

1. Obtain the **IBM Telco Customer Churn** dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) from its documented source (Kaggle / IBM sample datasets), subject to its usage terms.
2. Place the file at:
   `Data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Open and execute the notebooks in order using the `Python (Customer Churn ML)` kernel:
   - `Notebook/01_data_cleaning_and_eda.ipynb` → cleans `TotalCharges` and writes `Data/processed/cleaned_customer_churn.csv`
   - `Notebook/02_feature_engineering_and_pipeline.ipynb` → validates derived features & preprocessing pipelines
   - `Notebook/03_model_training_and_tuning.ipynb` → runs 5-fold CV, hyperparameter tuning, OOF threshold optimisation, and saves `models/churn_pipeline.joblib` + `models/model_metadata.json`
   - `Notebook/04_evaluation_and_insights.ipynb` → evaluates on the held-out test set and exports `reports/test_predictions.csv`, `reports/permutation_importance.csv`, `reports/model_feature_importance.csv`, and figures
   - `Notebook/05_prediction_and_validation.ipynb` → runs live inference and 7 validation checks
4. *(Optional refresh for public dashboard)* Recompute `reports/dashboard_metrics.json` from `reports/test_predictions.csv` across thresholds `0.100`–`0.800` (step `0.001`) so no individual test predictions are exposed publicly.

---

## Model Selection & Evaluation Methodology
- **Class Imbalance:** Training set has 73.46% Non-Churn vs 26.54% Churn; therefore **Average Precision** is used as the primary comparison metric alongside ROC-AUC, Precision, Recall, and F1.
- **Selected Model:** Tuned **Gradient Boosting** (`n_estimators=200`, `learning_rate=0.01`, `max_depth=5`, `subsample=0.9`, `min_samples_leaf=2`) — CV Average Precision `0.6701`, Test ROC-AUC `0.8438`, Test Average Precision `0.6525`.
- **Threshold Optimisation:** Optimal threshold **`0.2970`** was selected via **out-of-fold** cross-validated probabilities on the training set (maximizing F1). The Threshold Simulator in the UI displays retrospective aggregate metrics on the held-out test set (`n = 1,409`) and is not used to tune the threshold.

---

## Privacy & Demo Data Decisions
- **Excluded from Git:** `Data/raw/`, `Data/processed/`, and `reports/test_predictions.csv` are excluded via `.gitignore` so full datasets and individual customer-level records/predictions are not published.
- **Aggregate Metrics Only:** `reports/dashboard_metrics.json` stores only aggregate counts (`tp`, `tn`, `fp`, `fn`) and scalar metrics across thresholds `0.100`–`0.800`, with zero customer IDs or individual probabilities.
- **Fictional Demo Profiles:** `Data/sample/demo_customers.csv` contains 15 manually constructed fictional profiles (`DEMO-001` to `DEMO-015`) without actual churn labels; they are strictly for interactive UI demonstration and are never used to compute evaluation metrics.
