"""Serving layer. Run:  python app.py   then open http://127.0.0.1:5000"""
import io
import math
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
import config
from ml.extras import MAX_AGE
from ml.predictor import Predictor, load_bundle, validate_wine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
BUNDLE = load_bundle()          # cached in memory for every request
PREDICTOR = Predictor(BUNDLE)


def fail(*errors, code=400):
    return jsonify(errors=list(errors)), code


@app.get("/")
def home():
    return render_template("index.html", features=config.FEATURES,
                           defaults=BUNDLE["report"]["defaults"])


@app.get("/api/report")
def report():
    return jsonify(BUNDLE["report"])


@app.get("/sample.csv")
def sample():
    return send_from_directory(config.ROOT / "data", "sample.csv", as_attachment=True)


@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return fail("Send the wine values as JSON")
    wine, errors = validate_wine(body.get("wine"))
    try:
        base = float(body.get("base_price", 800))
        if not math.isfinite(base) or not 1 <= base <= 1_000_000:
            raise ValueError
    except (TypeError, ValueError):
        errors.append("base price must be between 1 and 1000000")
    try:
        age = float(body.get("wine_age"))
        if not 0 <= age <= MAX_AGE:
            raise ValueError
    except (TypeError, ValueError):
        errors.append("wine age must be between 0 and 50")
    if errors:
        return fail(*errors)
    return jsonify(PREDICTOR.analyse(wine, base, age))


@app.post("/predict-file")
def predict_file():
    f = request.files.get("file")
    if f is None or not f.filename.lower().endswith(".csv"):
        return fail("Choose a .csv file")
    try:
        df = pd.read_csv(io.BytesIO(f.read()))
    except Exception:
        return fail("The file could not be read as CSV")
    missing = [n for n in config.FEATURES if n not in df.columns]
    if missing:
        return fail("Missing columns: " + ", ".join(missing))
    if not 1 <= len(df) <= config.MAX_ROWS:
        return fail(f"The file must have 1 to {config.MAX_ROWS} rows")
    wines = []
    for i, row in enumerate(df[list(config.FEATURES)].to_dict("records"), start=2):
        row = {k: None if pd.isna(v) else v for k, v in row.items()}
        wine, errors = validate_wine(row)
        if errors:
            return fail(f"Line {i}: {errors[0]}")
        wines.append(wine)
    return jsonify(results=PREDICTOR.predict(wines))


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return fail("The file must be under 1 MB", code=413)


if __name__ == "__main__":
    app.run(debug=False)
