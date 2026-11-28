"""Input checks and Predictor."""
import math
import joblib
import numpy as np
import sklearn
import config
from ml.data import NAMES
from ml.explain import shapley_values
from ml.extras import age_guide, estimate_price
from ml.train import train_all


def load_bundle():
    """Load the saved model once. Retrain if it is missing or from another library version."""
    try:
        bundle = joblib.load(config.MODEL_PATH)
        if bundle["sklearn"] == sklearn.__version__ and bundle["version"] == config.MODEL_VERSION:
            return bundle
    except Exception:
        pass
    print("Training models (about one minute, first run only)...")
    return train_all()


def validate_wine(data):
    """Return (clean values, list of error messages)."""
    if not isinstance(data, dict):
        return {}, ["Input must be a set of named values"]
    clean, errors = {}, []
    for name, (unit, low, high) in config.FEATURES.items():
        raw = data.get(name)
        if raw is None or str(raw).strip() == "":
            errors.append(f"{name} is required")
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{name} must be a number")
            continue
        if not math.isfinite(v) or not low <= v <= high:
            errors.append(f"{name} must be between {low} and {high}")
        else:
            clean[name] = v
    if not errors and clean["free sulfur dioxide"] > clean["total sulfur dioxide"]:
        errors.append("free sulfur dioxide cannot be more than total sulfur dioxide")
    return clean, errors


class Predictor:
    def __init__(self, bundle):
        self.b = bundle

    def predict(self, wines):
        if not wines:
            return []
        X = np.array([[w[n] for n in NAMES] for w in wines])
        scores = self.b["regressor"].predict(X)
        probs = self.b["classifier"].predict_proba(X)[:, 1]
        return [{"score": round(float(s), 2), "good_score": round(float(p), 4), "good": bool(p >= 0.5)}
                for s, p in zip(scores, probs)]

    def analyse(self, wine, base_price, age):
        out = self.predict([wine])[0]
        x = [wine[n] for n in NAMES]
        base, phi = shapley_values(self.b["regressor"].predict, x, self.b["background"])
        out["explanation"] = {"average": round(base, 4), "contributions": sorted(
            ({"feature": n, "value": float(v)} for n, v in zip(NAMES, phi)),
            key=lambda d: -abs(d["value"]))}
        out["age"] = age_guide(wine, age)
        out["price"] = estimate_price(out["score"], base_price, age)
        out["warnings"] = [f"{n} is outside the training data range; the result is less reliable"
                           for n in NAMES if not self.b["report"]["train_range"][n][0] <= wine[n]
                           <= self.b["report"]["train_range"][n][1]]
        return out
