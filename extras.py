"""Age guide and price estimate.
IMPORTANT: the dataset has NO age or price columns, so neither is learned by a model.
Both are simple, visible rules for demonstration only."""

AGEING_RULES = [
    ("alcohol is 11% or more", lambda w: w["alcohol"] >= 11),
    ("pH is 3.4 or lower", lambda w: w["pH"] <= 3.4),
    ("volatile acidity is 0.5 or lower", lambda w: w["volatile acidity"] <= 0.5),
    ("sulphates are 0.65 or higher", lambda w: w["sulphates"] >= 0.65),
]
PRICE_STEP = 0.25        # 25% up or down for each quality point
REFERENCE_SCORE = 5.5
AGE_STEP = 0.05          # 5% more for each year of age
MAX_AGE = 50


def age_guide(wine, age):
    checks = [{"rule": text, "passed": bool(test(wine))} for text, test in AGEING_RULES]
    n = sum(c["passed"] for c in checks)
    label = "Drink young" if n <= 1 else "Short ageing may suit it" if n <= 2 else "Better candidate for ageing"
    return {"years": age, "label": label, "passed": n, "total": len(checks), "checks": checks}


def estimate_price(score, base_price, age):
    factor = max(0.25, 1 + PRICE_STEP * (score - REFERENCE_SCORE)) * (1 + AGE_STEP * age)
    return {"base": base_price, "factor": round(factor, 3), "estimate": round(base_price * factor, 2)}
