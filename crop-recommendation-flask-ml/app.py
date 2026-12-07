"""Flask web app: recommends a crop from soil nutrient and weather values."""
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "crop_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

app = Flask(__name__)

# (form field, model column, label, min, max)
FIELDS = [
    ("nitrogen", "N", "Nitrogen (N)", 0, 200),
    ("phosphorus", "P", "Phosphorus (P)", 0, 200),
    ("potassium", "K", "Potassium (K)", 0, 250),
    ("temperature", "temperature", "Temperature (°C)", 0, 60),
    ("humidity", "humidity", "Humidity (%)", 0, 100),
    ("ph", "ph", "Soil pH", 0, 14),
    ("rainfall", "rainfall", "Rainfall (mm)", 0, 500),
]

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


def parse_inputs(form):
    """Validate form values. Returns (values, errors)."""
    values, errors = [], []
    for name, _col, label, lo, hi in FIELDS:
        raw = (form.get(name) or "").strip()
        try:
            number = float(raw)
        except ValueError:
            errors.append(f"{label}: enter a valid number.")
            continue
        if not lo <= number <= hi:
            errors.append(f"{label}: must be between {lo} and {hi}.")
            continue
        values.append(number)
    return values, errors


@app.route("/", methods=["GET", "POST"])
def index():
    result, top3, errors = None, [], []
    form = request.form if request.method == "POST" else {}

    if request.method == "POST":
        if model is None:
            errors.append("Model not found. Run `python train_model.py` first.")
        else:
            values, errors = parse_inputs(request.form)
            if not errors:
                columns = [col for _n, col, *_ in FIELDS]
                frame = pd.DataFrame([values], columns=columns)
                result = str(model.predict(frame)[0])
                probs = model.predict_proba(frame)[0]
                ranked = sorted(zip(model.classes_, probs), key=lambda p: p[1], reverse=True)[:3]
                top3 = [(str(c), round(float(p) * 100, 1)) for c, p in ranked]

    return render_template("index.html", fields=FIELDS, form=form, result=result,
                           top3=top3, errors=errors, metrics=load_metrics())




if __name__ == "__main__":
    app.run(debug=True)
