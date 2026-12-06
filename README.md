# Customer Churn Prediction and Retention Analysis Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.14.5-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Frontend](https://img.shields.io/badge/Frontend-HTML%20CSS%20JavaScript-yellow)
![Backend](https://img.shields.io/badge/Backend-Python-blue)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

## Project Overview

Customer churn is a major business challenge in the telecommunications industry. Customers who discontinue their subscriptions can negatively impact recurring revenue, customer lifetime value, and business growth.

This project is an end-to-end supervised machine learning solution designed to identify customers who are likely to churn, understand factors associated with customer attrition, compare classification models, and support data-driven customer retention strategies.

The project covers the complete machine learning lifecycle, including data cleaning, exploratory data analysis, feature engineering, preprocessing, model training, cross-validation, hyperparameter tuning, threshold optimization, final evaluation, model serialization, and live inference through an interactive web application.

The final application uses a saved machine learning pipeline, allowing users to generate predictions without retraining the model.

| Project Information | Details |
|---|---|
| Domain | Telecommunications |
| Project Type | End-to-End Machine Learning |
| Learning Type | Supervised Learning |
| Problem Type | Binary Classification |
| Dataset | IBM Telco Customer Churn |
| Total Records | 7,043 |
| Original Columns | 21 |
| Original Predictive Features | 19 |
| Target Variable | Churn |
| Best Performing Model | Gradient Boosting Classifier |
| Primary Evaluation Metric | Average Precision |
| Optimized Decision Threshold | 0.297 |
| Application Type | Interactive Local Web Application |

---

## Business Problem

Telecommunication companies need to identify customers who are at risk of discontinuing their services before they leave.

Traditional retention campaigns may target customers without considering individual churn risk, resulting in inefficient resource allocation and unnecessary marketing costs.

This project addresses the problem by estimating customer churn probability using historical customer information, subscription details, billing patterns, contract information, and service usage.

---

## Project Objectives

- Identify customers with a high probability of churn.
- Understand customer characteristics associated with churn.
- Perform comprehensive exploratory data analysis.
- Build and compare multiple machine learning classification models.
- Address class imbalance through appropriate evaluation metrics.
- Optimize model hyperparameters using cross-validation.
- Select an appropriate classification threshold.
- Evaluate the final model on held-out test data.
- Understand important predictive features.
- Provide actionable customer retention recommendations.
- Develop an interactive web application for live predictions.
- Make the application reproducible and privacy-conscious.

---

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python 3.14.5 |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Data Preprocessing | ColumnTransformer, SimpleImputer, OneHotEncoder, StandardScaler |
| Model Validation | StratifiedKFold |
| Hyperparameter Optimization | GridSearchCV, RandomizedSearchCV |
| Model Serialization | Joblib |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Backend | Python HTTP Server, ThreadingHTTPServer |
| Communication | HTTP APIs, JSON |
| Development Environment | Jupyter Notebook, Antigravity IDE |
| Version Control | Git, GitHub |

---

## Dataset Description

The project uses the IBM Telco Customer Churn dataset containing 7,043 customer records and 21 original columns.

The dataset contains information about customer demographics, subscribed services, billing details, contract types, and churn status.

### Target Variable

| Value | Meaning |
|---|---|
| Churn = No | Customer did not churn |
| Churn = Yes | Customer churned |

The target variable is represented as binary values during machine learning:

- 0: Non-Churn
- 1: Churn

### Major Feature Categories

| Category | Features |
|---|---|
| Customer Demographics | gender, SeniorCitizen, Partner, Dependents |
| Customer Relationship | tenure, Contract |
| Telephone Services | PhoneService, MultipleLines |
| Internet Services | InternetService, OnlineSecurity, OnlineBackup, DeviceProtection |
| Additional Services | TechSupport, StreamingTV, StreamingMovies |
| Billing Information | PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |

The `customerID` column is used as an identifier and is not included as a predictive feature during model training.

### Class Distribution

| Class | Number of Customers | Percentage |
|---|---:|---:|
| Non-Churn | 5,174 | 73.46% |
| Churn | 1,869 | 26.54% |
| Total | 7,043 | 100% |

The dataset is moderately imbalanced. Therefore, accuracy alone is not sufficient for evaluating model performance.

---

## Project Architecture

```mermaid
flowchart TD
    A[IBM Telco Customer Churn Dataset] --> B[Data Cleaning]
    B --> C[Stratified Train-Test Split]

    C --> D[Training Dataset - 80%]
    C --> E[Held-Out Test Dataset - 20%]

    D --> F[Exploratory Data Analysis]
    F --> G[Feature Engineering]
    G --> H[Preprocessing Pipeline]
    H --> I[Model Training]
    I --> J[Cross-Validation and Hyperparameter Tuning]
    J --> K[Best Model Selection]
    K --> L[OOF Threshold Optimization]

    L --> M[Final Model Evaluation]
    E --> M

    L --> N[Saved Model Pipeline]
    M --> O[Evaluation Reports and Charts]

    N --> P[Python Backend API]
    O --> P
    Q[Fictional Demo Customers] --> P

    R[HTML CSS JavaScript Frontend] <--> P
    P --> S[Churn Probability and Risk Assessment]
```

---

## Machine Learning Workflow

### 1. Problem Definition

The business problem is formulated as a supervised binary classification task.

The objective is to estimate the probability that a customer will churn based on available customer information.

### 2. Data Cleaning

The data cleaning process includes:

- Dataset inspection.
- Data type verification.
- Missing value analysis.
- Duplicate record analysis.
- Outlier analysis.
- Conversion of `TotalCharges` into numerical format.
- Handling missing `TotalCharges` values for customers with zero tenure.
- Saving the cleaned dataset for further processing.

### 3. Train-Test Split

The dataset is divided using a stratified 80:20 train-test split.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training Set | 80% | 5,634 |
| Testing Set | 20% | 1,409 |

Stratification preserves the original class distribution across both datasets.

The held-out test set is reserved for final evaluation and is not used for model selection, hyperparameter tuning, or decision threshold optimization.

### 4. Exploratory Data Analysis

Exploratory Data Analysis is performed to understand customer behavior and identify patterns associated with churn.

The analysis includes:

- Univariate Analysis
- Bivariate Analysis
- Multivariate Analysis
- Numerical Feature Distributions
- Categorical Feature Distributions
- Correlation Analysis
- Customer Churn Rate Analysis
- Contract and Internet Service Analysis

#### Correlation Heatmap

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

#### Multivariate Analysis

![Tenure and Monthly Charges](reports/figures/scatter_tenure_monthly_churn.png)

#### Contract and Internet Service Analysis

![Contract Internet Churn Heatmap](reports/figures/heatmap_contract_internet_churn.png)

### 5. Feature Engineering

Additional features are created to represent customer behavior more effectively.

| Engineered Feature | Description |
|---|---|
| ServiceCount | Number of applicable subscribed services |
| AutomaticPayment | Indicates whether automatic payment is enabled |
| TenureGroup | Groups customers according to tenure |
| AvgMonthlySpend | Represents average spending derived from customer billing information |

The same feature engineering logic is applied during model training and live prediction to maintain consistency.

### 6. Data Preprocessing

Scikit-learn preprocessing pipelines are used to transform the input features.

The preprocessing workflow includes:

- Numerical and categorical feature separation.
- Missing value imputation.
- One-Hot Encoding of categorical variables.
- Numerical feature scaling where appropriate.
- Handling unseen categorical values.
- Combining transformations using ColumnTransformer.
- Integrating preprocessing and classification using Pipeline.

Learned preprocessing transformations are fitted on training data within the relevant training or cross-validation fold to reduce the risk of data leakage.

### 7. Model Training and Comparison

A baseline classifier and four supervised machine learning algorithms are evaluated.

| Model | Purpose |
|---|---|
| Dummy Classifier | Establishes baseline performance |
| Logistic Regression | Linear and interpretable classification |
| Decision Tree Classifier | Captures nonlinear decision rules |
| Random Forest Classifier | Ensemble learning using multiple decision trees |
| Gradient Boosting Classifier | Sequential ensemble learning to improve predictive performance |

### 8. Cross-Validation and Hyperparameter Tuning

Stratified 5-Fold Cross-Validation is used for model comparison.

Hyperparameter optimization is performed using:

- GridSearchCV
- RandomizedSearchCV

Average Precision is used as the primary model selection metric because of the imbalanced target distribution.

#### Cross-Validation Model Comparison

![Cross Validation Model Comparison](reports/figures/cv_model_comparison.png)

### 9. Best Model Selection

The tuned Gradient Boosting Classifier is selected as the final model based on cross-validation performance.

#### Selected Hyperparameters

| Hyperparameter | Value |
|---|---:|
| n_estimators | 200 |
| learning_rate | 0.01 |
| max_depth | 5 |
| subsample | 0.9 |
| min_samples_leaf | 2 |

### 10. Decision Threshold Optimization

Instead of relying exclusively on the default classification threshold of 0.50, the decision threshold is optimized using out-of-fold predictions generated from the training dataset.

The selected threshold maximizes the F1-score on these out-of-fold predictions.

| Threshold Type | Value |
|---|---:|
| Default Threshold | 0.500 |
| Optimized Threshold | 0.297 |

The optimized threshold improves sensitivity towards customers who may churn, while introducing a trade-off between precision and recall.

#### Threshold Optimization

![Threshold Optimization](reports/figures/threshold_optimisation.png)

---

## Final Model Performance

The selected model is evaluated on the held-out test dataset containing 1,409 customers.

| Metric | Value |
|---|---:|
| Selected Model | Gradient Boosting Classifier |
| Cross-Validation Average Precision | 0.6701 |
| Test ROC-AUC | 0.8438 |
| Test Average Precision | 0.6525 |
| Optimized Decision Threshold | 0.297 |
| Validation Checks | 7/7 Passed |

### Evaluation Metrics

The following metrics are used to evaluate classification performance:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix

Average Precision summarizes precision-recall performance and is particularly useful when evaluating models on imbalanced classification problems.

### Confusion Matrix Comparison

| Metric | Default Threshold (0.500) | Optimized Threshold (0.297) |
|---|---:|---:|
| True Positive | 173 | 281 |
| True Negative | 956 | 795 |
| False Positive | 79 | 240 |
| False Negative | 201 | 93 |

The optimized threshold identifies more customers who actually churn, while increasing the number of false-positive predictions.

This trade-off is important in customer retention applications, where missing a potentially churning customer may result in lost revenue. However, the final operational threshold should also consider the cost and effectiveness of retention interventions.

![Confusion Matrix Comparison](reports/figures/confusion_matrices.png)

### ROC Curve

![ROC Curve](reports/figures/roc_curve.png)

---

## Model Explainability and Feature Importance

Model interpretability helps understand which features contribute to churn predictions.

Two feature importance approaches are included:

1. Gradient Boosting Internal Feature Importance
2. Permutation Feature Importance

These methods provide complementary insights into the predictive importance of customer characteristics.

### Gradient Boosting Feature Importance

![Model Feature Importance](reports/figures/model_feature_importance.png)

### Permutation Feature Importance

![Permutation Feature Importance](reports/figures/permutation_importance.png)

Feature importance represents predictive association and should not be interpreted as proof of causation.

---

## Business Insights and Customer Retention Strategies

Exploratory analysis and model evaluation support the identification of customer segments that may benefit from targeted retention strategies.

| Observed Pattern | Suggested Retention Strategy |
|---|---|
| Customers with shorter tenure may have higher churn risk | Improve onboarding and early customer engagement |
| Month-to-month contract customers may be more likely to churn | Offer suitable long-term subscription plans |
| Customers with higher monthly charges may require additional attention | Provide personalized and transparent pricing options |
| Customers without technical support or security services may be vulnerable | Improve service awareness and customer support |
| Customers using certain payment methods may show higher churn rates | Offer convenient and optional automatic payment facilities |
| Customers with high predicted churn probability | Prioritize personalized retention outreach |

These strategies are recommendations based on observed associations. Their effectiveness should be validated through appropriate business experiments before implementation.

---

## Model Serialization and Live Inference

The final trained machine learning pipeline is saved using Joblib.

The saved artifact contains the fitted preprocessing components and the trained Gradient Boosting classifier.

```python
joblib.dump(best_model_pipeline, "models/churn_pipeline.joblib")
```

During application startup, the saved pipeline is loaded into memory.

```python
pipeline = joblib.load("models/churn_pipeline.joblib")
```

The application uses the same feature engineering logic followed during model training.

This approach avoids retraining the model every time the application starts.

### Saved Model Artifacts

| File | Purpose |
|---|---|
| churn_pipeline.joblib | Fitted preprocessing pipeline and trained classifier |
| model_metadata.json | Model configuration, feature columns, hyperparameters and evaluation metrics |
| optimal_threshold.txt | Optimized classification threshold |

Only trusted model artifacts should be loaded using Joblib.

---

## Interactive Web Application

The project includes a lightweight interactive web application built using HTML, CSS, Vanilla JavaScript, and Python's built-in HTTP server.

The application contains three major sections.

### 1. Live Customer Churn Predictor

- Accepts customer information through an interactive form.
- Supports randomly selected fictional demo customers.
- Applies the required feature engineering.
- Generates churn probability using the saved model.
- Displays customer risk level.
- Compares predictions using default and optimized thresholds.
- Provides customer retention suggestions.

### 2. Model Comparison and Hyperparameter Tuning

- Displays cross-validation model comparison.
- Presents hyperparameter tuning results.
- Shows evaluation metrics.
- Includes an interactive decision threshold simulator.
- Displays confusion matrix statistics at different thresholds.

### 3. Feature Importance and Evaluation Charts

- Displays feature importance results.
- Presents model evaluation charts.
- Provides exploratory data analysis visualizations.
- Supports interpretation of customer churn patterns.

### Application Prediction Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as HTML CSS JavaScript
    participant API as Python Backend
    participant FE as Feature Engineering
    participant ML as Saved ML Pipeline

    User->>UI: Enter Customer Information
    UI->>API: POST /api/predict
    API->>FE: Process Customer Features
    FE->>ML: Transformed Customer Input
    ML-->>API: Churn Probability
    API->>API: Apply Decision Threshold
    API-->>UI: Prediction and Risk Details
    UI-->>User: Display Prediction Results
```

---

## Interactive Threshold Simulator

The application includes a threshold simulator that demonstrates how different classification thresholds affect model evaluation.

The simulator supports thresholds from 0.100 to 0.800 with a step size of 0.001.

A total of 701 threshold configurations are available.

The simulator displays:

- True Positives
- True Negatives
- False Positives
- False Negatives
- Accuracy
- Precision
- Recall
- F1-score

The metrics are precomputed using genuine held-out test predictions and stored in:

`reports/dashboard_metrics.json`

The application uses aggregate evaluation statistics instead of exposing individual customer predictions.

The simulator is intended for retrospective evaluation and educational demonstration. It is not used to select a new optimal threshold using the held-out test dataset.

---

## Project Directory Structure

```text
Customer-Churn-Prediction/
│
├── Data/
│   ├── sample/
│   │   └── demo_customers.csv
│   ├── raw/                       # Local only
│   └── processed/                 # Local only
│
├── Notebook/
│   ├── 01_data_cleaning_and_eda.ipynb
│   ├── 02_feature_engineering_and_pipeline.ipynb
│   ├── 03_model_training_and_tuning.ipynb
│   ├── 04_evaluation_and_insights.ipynb
│   ├── 05_prediction_and_validation.ipynb
│   └── code.ipynb
│
├── models/
│   ├── churn_pipeline.joblib
│   ├── model_metadata.json
│   └── optimal_threshold.txt
│
├── reports/
│   ├── figures/
│   │   ├── confusion_matrices.png
│   │   ├── correlation_heatmap.png
│   │   ├── cv_model_comparison.png
│   │   ├── heatmap_contract_internet_churn.png
│   │   ├── model_feature_importance.png
│   │   ├── permutation_importance.png
│   │   ├── roc_curve.png
│   │   ├── scatter_tenure_monthly_churn.png
│   │   └── threshold_optimisation.png
│   │
│   ├── cv_model_comparison.csv
│   ├── dashboard_metrics.json
│   ├── model_feature_importance.csv
│   └── permutation_importance.csv
│
├── frontend/
│   └── index.html
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

The raw and processed datasets, individual test prediction records, and local virtual environment are intentionally excluded from Git version control.

---

## Jupyter Notebook Guide

| Notebook | Purpose |
|---|---|
| [01_data_cleaning_and_eda.ipynb](Notebook/01_data_cleaning_and_eda.ipynb) | Data understanding, cleaning, splitting and exploratory analysis |
| [02_feature_engineering_and_pipeline.ipynb](Notebook/02_feature_engineering_and_pipeline.ipynb) | Feature engineering and preprocessing |
| [03_model_training_and_tuning.ipynb](Notebook/03_model_training_and_tuning.ipynb) | Model comparison, cross-validation, tuning, threshold optimization and model saving |
| [04_evaluation_and_insights.ipynb](Notebook/04_evaluation_and_insights.ipynb) | Final evaluation, feature importance and business recommendations |
| [05_prediction_and_validation.ipynb](Notebook/05_prediction_and_validation.ipynb) | Live inference and validation checks |
| [code.ipynb](Notebook/code.ipynb) | Complete combined end-to-end machine learning notebook |

For academic evaluation, `Notebook/code.ipynb` provides the complete machine learning workflow in a single notebook.

The modular notebooks provide a phase-wise understanding of the project.

---

## Installation and Setup

The original development environment uses Python 3.14.5.

Using compatible Python and dependency versions is important when loading the serialized Scikit-learn model.

### Workflow A — Run the Existing Application

The application can run using the saved model, fictional demo dataset, and aggregate evaluation reports.

Downloading the original dataset or retraining the model is not required.

### Step 1: Clone the Repository

```bash
git clone https://github.com/anamika0001/Customer-Churn-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Customer-Churn-Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv churn-ml-env
```

### Step 4: Install Required Dependencies

For Windows PowerShell:

```powershell
.\churn-ml-env\Scripts\python.exe -m pip install -r requirements.txt
```

For Linux or macOS:

```bash
./churn-ml-env/bin/python -m pip install -r requirements.txt
```

### Step 5: Run the Application

For Windows PowerShell:

```powershell
.\churn-ml-env\Scripts\python.exe app.py
```

For Linux or macOS:

```bash
./churn-ml-env/bin/python app.py
```

### Step 6: Open the Application

Open the following URL in your browser:

http://127.0.0.1:8501

The application runs locally using Python's built-in HTTP server.

To stop the application, press `Ctrl + C` in the terminal where the server is running.

---

## Backend API Endpoints

| HTTP Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the web application |
| GET | `/api/dashboard` | Returns aggregate metrics, model metadata and evaluation results |
| GET | `/api/random-demo-customer` | Returns a random fictional customer profile |
| POST | `/api/predict` | Generates customer churn predictions |
| GET | `/figures/<filename>.png` | Serves saved analytical and evaluation charts |

The frontend communicates with the Python backend using HTTP requests and JSON responses.

---

## Workflow B — Reproduce Model Training

The original machine learning workflow can be reproduced separately from the existing application.

### Step 1: Obtain the Dataset

Obtain the IBM Telco Customer Churn dataset:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset is available through IBM sample datasets and Kaggle, subject to the applicable dataset usage terms.

### Step 2: Prepare the Data Directory

Create the following directories if they do not exist:

```text
Data/
├── raw/
└── processed/
```

Place the original dataset at:

```text
Data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### Step 3: Configure the Jupyter Environment

Use the Python virtual environment created during installation.

Install Jupyter and IPykernel if they are not already available.

For Windows:

```powershell
.\churn-ml-env\Scripts\python.exe -m pip install jupyter ipykernel
```

Register the Jupyter kernel:

```powershell
.\churn-ml-env\Scripts\python.exe -m ipykernel install --user --name churn-ml-kernel --display-name "Python (Customer Churn ML)"
```

### Step 4: Execute the Notebooks

Execute the notebooks in the following order:

1. `01_data_cleaning_and_eda.ipynb`
2. `02_feature_engineering_and_pipeline.ipynb`
3. `03_model_training_and_tuning.ipynb`
4. `04_evaluation_and_insights.ipynb`
5. `05_prediction_and_validation.ipynb`

Alternatively, use `Notebook/code.ipynb` to review and execute the combined workflow.

### Step 5: Generate Model Artifacts

The training and evaluation workflow generates:

- Cleaned customer dataset
- Trained machine learning pipeline
- Model metadata
- Optimized decision threshold
- Model comparison reports
- Individual test predictions for local evaluation
- Feature importance reports
- Evaluation charts

If the model is retrained, regenerate `reports/dashboard_metrics.json` from the new held-out test predictions using the updated model and the same threshold evaluation methodology.

For each threshold from 0.100 to 0.800 in increments of 0.001:

- Convert predicted probabilities into binary predictions.
- Calculate TP, TN, FP and FN.
- Calculate accuracy, precision, recall, F1-score and specificity.
- Store only aggregate statistics in the dashboard JSON.
- Preserve the JSON structure expected by the frontend.

The existing repository includes the generated dashboard artifact for the saved model. Automatic regeneration is not assumed to be available as a separate published script.

Model retraining is not necessary for running the existing web application.

---

## Validation and Testing

The project includes validation checks for essential machine learning functionality.

| Validation Check | Reported Status |
|---|---|
| Feature engineering execution | Passed |
| Zero-tenure handling | Passed |
| Saved pipeline loading | Passed |
| Prediction probability output | Passed |
| Prediction helper functionality | Passed |
| Model metadata validation | Passed |
| Train-test separation check | Passed |

The application was also tested using a simulated public repository without requiring the original raw dataset, processed dataset, or individual test prediction records.

Reported application verification includes:

- Web server startup
- Frontend loading
- Live prediction API
- Fictional demo customer selection
- Dashboard API
- Evaluation chart availability
- Aggregate threshold metric consistency

---

## Privacy and Security

The project follows a privacy-conscious publication approach.

### Excluded Files

The following files and directories are excluded through `.gitignore`:

- Local virtual environments
- Raw customer dataset
- Processed customer dataset
- Individual test predictions
- Environment variables
- Credentials and secret files
- Python cache files
- Jupyter checkpoints
- IDE-specific settings
- Temporary and backup files

### Fictional Demo Dataset

The publicly available `Data/sample/demo_customers.csv` contains 15 fictional customer profiles.

These profiles:

- Are manually constructed for demonstration.
- Do not contain actual customer churn outcomes.
- Are used only for interactive predictions.
- Are not used for model training or evaluation.

### Aggregate Evaluation Statistics

The public dashboard uses aggregate evaluation statistics instead of individual customer-level prediction records.

This allows the application to demonstrate model performance without requiring publication of the complete dataset.

---

## Project Limitations

- The model is trained using a single telecommunications benchmark dataset.
- Performance may vary when applied to customers from other telecommunications companies.
- Customer behavior and churn patterns may change over time.
- Predicted probabilities represent model estimates rather than guaranteed outcomes.
- Feature importance does not establish causal relationships.
- The optimized threshold is selected using F1-score and does not directly incorporate financial retention costs.
- The web application is designed for local demonstration and academic use.
- Python's built-in HTTP server is not intended for production-grade public deployment.

---

## Future Enhancements

- Deploy the application using a production-ready web framework.
- Develop a dedicated REST API using FastAPI or Flask.
- Introduce customer-level model explanations using SHAP.
- Implement cost-sensitive threshold optimization.
- Evaluate additional classification algorithms.
- Introduce probability calibration.
- Implement batch prediction for multiple customers.
- Integrate a database for controlled customer information management.
- Implement model monitoring and data drift detection.
- Develop automated model retraining and deployment pipelines.
- Validate customer retention recommendations through business experiments.

---

## Conclusion

This project demonstrates the complete lifecycle of a supervised machine learning classification system, from business problem formulation and data preprocessing to model optimization, evaluation, explainability, serialization, and interactive prediction.

The tuned Gradient Boosting classifier achieves a test ROC-AUC of 0.8438 and a test Average Precision of 0.6525.

The optimized decision threshold of 0.297 increases the identification of potentially churning customers compared with the default threshold, while introducing a precision-recall trade-off.

The interactive application demonstrates how machine learning predictions can support customer retention decisions through a reproducible and user-friendly interface.

---

## Author

**Anamika Yadav**

Computer Science and Engineering

GitHub: [anamika0001](https://github.com/anamika0001)

### Academic Project

Capstone I — Machine Learning

**Customer Churn Prediction and Retention Analysis Using Machine Learning**

---

## Acknowledgements

- IBM Telco Customer Churn Dataset
- Scikit-learn
- Pandas and NumPy
- Matplotlib and Seaborn
- Jupyter Notebook
- Open-source Python community
