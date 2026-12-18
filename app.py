
import json
import os
import sqlite3
from datetime import datetime
import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder="static")
CORS(app)

DB_PATH = "predictions.db"

# Load tabular ML model, preprocessor, and saved evaluation metrics
MODEL_PATH = "models/uci_heart_model.pkl"
PRE_PATH = "models/uci_preprocessor.pkl"
if not (os.path.exists(MODEL_PATH) and os.path.exists(PRE_PATH) and os.path.exists("models/metrics.json")):
    raise FileNotFoundError("Missing files in models/: uci_heart_model.pkl, uci_preprocessor.pkl, metrics.json.")

tab_model = joblib.load(MODEL_PATH)   # the classifier
pre = joblib.load(PRE_PATH)           # the preprocessor
with open("models/metrics.json", "r", encoding="utf-8") as fp:
    METRICS = json.load(fp)
BASELINE = METRICS["baseline"]

CP = ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
RESTECG = ["normal", "st-t abnormality", "lv hypertrophy"]
SLOPE = ["upsloping", "flat", "downsloping"]
THAL = ["normal", "fixed defect", "reversable defect"]

LABELS = {
    "age": lambda v: f"Age {int(v)}",
    "sex": lambda v: v,
    "cp": lambda v: f"Chest pain: {v}",
    "trestbps": lambda v: f"Blood pressure {int(v)}",
    "chol": lambda v: f"Cholesterol {int(v)}",
    "fbs": lambda v: "High fasting sugar" if v else "Normal fasting sugar",
    "restecg": lambda v: f"Resting ECG: {v}",
    "thalch": lambda v: f"Max heart rate {int(v)}",
    "exang": lambda v: "Exercise angina: Yes" if v else "Exercise angina: No",
    "oldpeak": lambda v: f"ST depression {float(v):.1f}",
    "slope": lambda v: f"ST slope: {v}",
    "ca": lambda v: f"Vessels coloured: {int(v)}",
    "thal": lambda v: f"Thalassemia: {v}",
}


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                patient_name TEXT,
                age INTEGER,
                sex TEXT,
                cp TEXT,
                trestbps REAL,
                chol REAL,
                thalch REAL,
                probability REAL NOT NULL,
                risk_band TEXT NOT NULL
            )
        """)


init_db()


def to_dict(d):
    return {
        "age": float(d["age"]),
        "sex": "Male" if int(d["sex"]) else "Female",
        "cp": CP[int(d["cp"])],
        "trestbps": float(d["trestbps"]),
        "chol": float(d["chol"]),
        "fbs": float(d["fbs"]),
        "restecg": RESTECG[int(d["restecg"])],
        "thalch": float(d["thalch"]),
        "exang": float(d["exang"]),
        "oldpeak": float(d["oldpeak"]),
        "slope": SLOPE[int(d["slope"])],
        "ca": float(d["ca"]),
        "thal": THAL[int(d["thal"])],
    }


def explain_prediction(row_dict, full_prob):
    """Measure probability shift when each feature is set to the training baseline."""
    impacts = []
    for col, val in row_dict.items():
        if val == BASELINE[col]:
            continue
        perturbed = dict(row_dict)
        perturbed[col] = BASELINE[col]
        p_without = float(tab_model.predict_proba(pre.transform(pd.DataFrame([perturbed])))[0][1])
        delta = full_prob - p_without
        if abs(delta) >= 0.01:
            impacts.append([LABELS[col](val), round(delta, 4)])
    impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    return impacts[:5]


def get_band(prob):
    if prob >= 0.66:
        return "Elevated risk"
    if prob >= 0.33:
        return "Moderate risk"
    return "Lower risk"


@app.get("/")
def index():
    return send_from_directory("static", "heart-risk.html")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify(error="Invalid or missing JSON payload."), 400
    try:
        row_dict = to_dict(data)
        prob = float(tab_model.predict_proba(pre.transform(pd.DataFrame([row_dict])))[0][1])
        factors = explain_prediction(row_dict, prob)
        band = get_band(prob)

        patient_name = (data.get("patient_name") or "Anonymous").strip() or "Anonymous"
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """INSERT INTO history
                   (created_at, patient_name, age, sex, cp, trestbps, chol, thalch, probability, risk_band)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M"),
                    patient_name,
                    int(row_dict["age"]),
                    row_dict["sex"],
                    row_dict["cp"],
                    row_dict["trestbps"],
                    row_dict["chol"],
                    row_dict["thalch"],
                    round(prob, 4),
                    band,
                ),
            )
    except Exception as e:
        return jsonify(error=str(e)), 400

    return jsonify(probability=prob, band=band, factors=factors)


@app.get("/api/metrics")
def api_metrics():
    return jsonify(METRICS)


@app.get("/api/history")
def get_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM history ORDER BY id DESC LIMIT 50").fetchall()
    return jsonify([dict(r) for r in rows])


@app.delete("/api/history")
def clear_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM history")
    return jsonify(ok=True)


@app.get("/health")
def health():
    return jsonify(ok=True, best_model=METRICS["best_model"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)