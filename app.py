"""
app.py
======
Lightweight web server for the Customer Churn Prediction & Model Comparison Frontend.
Uses Python's built-in http.server (no extra installs needed in churn-ml-env).
Self-contained for public GitHub clones: requires only models/, aggregate reports/,
and fictional Data/sample/demo_customers.csv (no raw/processed datasets or individual
test predictions needed at runtime).

Run from project root:
    churn-ml-env\\Scripts\\python.exe app.py
"""
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DEMO_CSV = ROOT / "Data" / "sample" / "demo_customers.csv"

# Load trained pipeline, metadata, aggregate reports, and fictional demo profiles
PIPELINE = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
    METADATA = json.load(f)

with open(REPORTS_DIR / "dashboard_metrics.json", encoding="utf-8") as f:
    DASHBOARD_METRICS = json.load(f)

CV_DF = pd.read_csv(REPORTS_DIR / "cv_model_comparison.csv")
PERM_DF = pd.read_csv(REPORTS_DIR / "permutation_importance.csv")
DEMO_DF = pd.read_csv(DEMO_CSV)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply identical feature engineering used during training."""
    df = df.copy()
    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
        "MultipleLines", "PhoneService",
    ]
    df["ServiceCount"] = df[service_cols].apply(lambda r: (r == "Yes").sum(), axis=1)
    auto_methods = {"Bank transfer (automatic)", "Credit card (automatic)"}
    df["AutomaticPayment"] = df["PaymentMethod"].isin(auto_methods).astype(int)
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=[0, 12, 24, 48, float("inf")],
        labels=["New", "Mid", "Established", "Loyal"], right=True,
    ).astype(str)
    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
    return df


def build_recommendations(payload: dict) -> list[str]:
    """Generate rule-grounded retention tips matching EDA risk drivers."""
    tips = []
    if payload.get("Contract") == "Month-to-month":
        tips.append("Offer a 1-year or 2-year contract upgrade discount (month-to-month churn is ~42.8% vs ~2.9% on 2-year plans).")
    if float(payload.get("tenure", 0)) <= 12:
        tips.append("Enroll in early-tenure onboarding check-ins at 3, 6, and 9 months (churner median tenure is 10 months).")
    if payload.get("PaymentMethod") == "Electronic check":
        tips.append("Incentivize switching from Electronic Check (~45.7% churn) to Automatic Bank Transfer or Credit Card (<17% churn).")
    if payload.get("InternetService") == "Fiber optic" and (
        payload.get("OnlineSecurity") == "No" or payload.get("TechSupport") == "No"
    ):
        tips.append("Bundle Online Security or Tech Support with Fiber Optic to improve perceived value and reduce early attrition.")
    if not tips:
        tips.append("Low immediate risk profile — maintain standard loyalty engagement and periodic satisfaction check-ins.")
    return tips


DASHBOARD_CACHE = {
    "metadata": {
        "model_name": METADATA["model_name"],
        "optimal_threshold": METADATA["optimal_threshold"],
        "default_threshold": DASHBOARD_METRICS.get("default_threshold", 0.5),
        "cv_avg_precision": METADATA["cv_avg_precision"],
        "test_roc_auc": METADATA["test_roc_auc"],
        "test_avg_precision": METADATA["test_avg_precision"],
        "saved_at": METADATA.get("saved_at", ""),
        "feature_count": len(METADATA["feature_columns"]),
    },
    "cv_comparison": CV_DF.round(4).to_dict(orient="records"),
    "tuning_comparison": [
        {"model": "Logistic Regression", "default_ap": 0.6655, "tuned_ap": 0.6656, "method": "GridSearchCV"},
        {"model": "Random Forest", "default_ap": 0.6141, "tuned_ap": 0.6619, "method": "RandomizedSearchCV"},
        {"model": "Gradient Boosting", "default_ap": 0.6537, "tuned_ap": 0.6701, "method": "RandomizedSearchCV (Best)"},
    ],
    "permutation_importance": PERM_DF.head(15).round(5).to_dict(orient="records"),
    "threshold_methodology_note": DASHBOARD_METRICS.get("methodology_note", ""),
    "test_set_size": DASHBOARD_METRICS.get("test_set_size", 1409),
    "threshold_metrics": DASHBOARD_METRICS["thresholds"],
    "figures": sorted([p.name for p in FIGURES_DIR.glob("*.png")]),
}


class ChurnHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path):
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_file(FRONTEND_DIR / "index.html")
        elif path == "/api/dashboard":
            self._send_json(200, DASHBOARD_CACHE)
        elif path == "/api/random-demo-customer":
            sample_row = DEMO_DF.sample(1).iloc[0]
            rec = sample_row.to_dict()
            rec["tenure"] = int(rec["tenure"])
            rec["SeniorCitizen"] = int(rec["SeniorCitizen"])
            rec["MonthlyCharges"] = float(rec["MonthlyCharges"])
            rec["TotalCharges"] = float(rec["TotalCharges"])
            self._send_json(200, {
                "customer": rec,
                "note": "Fictional demo customer — no actual churn outcome available.",
            })
        elif path.startswith("/figures/"):
            fname = Path(path).name
            self._send_file(FIGURES_DIR / fname)
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            threshold = float(payload.pop("threshold", METADATA["optimal_threshold"]))

            row = {
                "customerID": str(payload.get("customerID", "WEB-DEMO")),
                "gender": str(payload.get("gender", "Female")),
                "SeniorCitizen": int(payload.get("SeniorCitizen", 0)),
                "Partner": str(payload.get("Partner", "No")),
                "Dependents": str(payload.get("Dependents", "No")),
                "tenure": int(float(payload.get("tenure", 1))),
                "PhoneService": str(payload.get("PhoneService", "Yes")),
                "MultipleLines": str(payload.get("MultipleLines", "No")),
                "InternetService": str(payload.get("InternetService", "Fiber optic")),
                "OnlineSecurity": str(payload.get("OnlineSecurity", "No")),
                "OnlineBackup": str(payload.get("OnlineBackup", "No")),
                "DeviceProtection": str(payload.get("DeviceProtection", "No")),
                "TechSupport": str(payload.get("TechSupport", "No")),
                "StreamingTV": str(payload.get("StreamingTV", "No")),
                "StreamingMovies": str(payload.get("StreamingMovies", "No")),
                "Contract": str(payload.get("Contract", "Month-to-month")),
                "PaperlessBilling": str(payload.get("PaperlessBilling", "Yes")),
                "PaymentMethod": str(payload.get("PaymentMethod", "Electronic check")),
                "MonthlyCharges": float(payload.get("MonthlyCharges", 70.0)),
                "TotalCharges": float(payload.get("TotalCharges", 70.0)),
            }

            df_fe = engineer_features(pd.DataFrame([row]))
            X = df_fe[METADATA["feature_columns"]]
            prob = float(PIPELINE.predict_proba(X)[0, 1])

            if prob >= 0.65:
                risk = "Critical"
            elif prob >= threshold:
                risk = "High"
            elif prob >= 0.18:
                risk = "Moderate"
            else:
                risk = "Low"

            self._send_json(200, {
                "probability": round(prob, 4),
                "probability_pct": round(prob * 100, 1),
                "threshold_used": round(threshold, 4),
                "predicted_churn_opt": int(prob >= threshold),
                "predicted_churn_050": int(prob >= 0.50),
                "risk_level": risk,
                "engineered": {
                    "ServiceCount": int(df_fe["ServiceCount"].iloc[0]),
                    "AutomaticPayment": int(df_fe["AutomaticPayment"].iloc[0]),
                    "TenureGroup": str(df_fe["TenureGroup"].iloc[0]),
                    "AvgMonthlySpend": round(float(df_fe["AvgMonthlySpend"].iloc[0]), 2),
                },
                "recommendations": build_recommendations(row),
            })
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def main():
    host, port = "127.0.0.1", 8501
    server = ThreadingHTTPServer((host, port), ChurnHandler)
    print(f"Customer Churn Frontend running at http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
