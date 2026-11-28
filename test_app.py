import io
import pandas as pd
import pytest
from app import app, BUNDLE, PREDICTOR
from ml.data import NAMES, clean_data, oversample
from ml.predictor import validate_wine

WINE = BUNDLE["report"]["defaults"]


@pytest.fixture
def client():
    return app.test_client()


def test_ut01_clean_data():
    row = {n: 1.0 for n in NAMES} | {"quality": 5}
    other = row | {"quality": 6, "pH": None}
    out = clean_data(pd.DataFrame([row, row, other]))
    assert len(out) == 2 and not out.isna().any().any()


def test_ut02_oversample():
    _, y = oversample([[i] for i in range(10)], [0] * 8 + [1] * 2)
    assert list(y).count(0) == list(y).count(1) == 8


def test_ut03_range():
    assert "pH must be between" in validate_wine(WINE | {"pH": 9})[1][0]


def test_ut04_sulfur():
    assert validate_wine(WINE | {"free sulfur dioxide": 50, "total sulfur dioxide": 20})[1]


def test_ut05_predict(client):
    r = client.post("/predict", json={"wine": WINE, "base_price": 800, "wine_age": 2})
    assert r.status_code == 200 and 3 <= r.json["score"] <= 8


def test_ut06_shapley_adds_up():
    out = PREDICTOR.analyse(WINE, 800, 2)
    e = out["explanation"]
    assert e["average"] + sum(c["value"] for c in e["contributions"]) == pytest.approx(out["score"], abs=0.01)


def test_ut07_missing_column(client):
    text = pd.DataFrame([WINE]).drop(columns="alcohol").to_csv(index=False)
    r = client.post("/predict-file", data={"file": (io.BytesIO(text.encode()), "a.csv")})
    assert r.status_code == 400 and r.json["errors"] == ["Missing columns: alcohol"]


def test_ut08_empty():
    assert PREDICTOR.predict([]) == []


def test_ut09_beats_baseline():
    R = BUNDLE["report"]
    best = next(m for m in R["regression"] if m["model"] == R["best_regressor"])
    assert best["mae"] < R["regression"][0]["mae"]
    name, bal = R["best_classifier"].split("|")
    clf = next(m for m in R["classification"] if m["model"] == name and m["balanced"] == (bal == "True"))
    assert clf["f1"] > R["classification"][0]["f1"]


@pytest.mark.parametrize("body", [None, [], {}, {"wine": WINE, "base_price": "x"}])
def test_ut10_bad_body(client, body):
    assert client.post("/predict", json=body).status_code == 400


def test_pages_and_sample(client):
    assert client.get("/").status_code == 200
    with open("data/sample.csv", "rb") as f:
        r = client.post("/predict-file", data={"file": (f, "sample.csv")})
    assert r.status_code == 200 and len(r.json["results"]) == 10


def test_ut11_age_changes_price():
    new, old = (PREDICTOR.analyse(WINE, 800, a)["price"]["estimate"] for a in (0, 10))
    assert old == pytest.approx(new * 1.5, abs=0.02)


@pytest.mark.parametrize("age", [None, -1, 51, "x", "nan"])
def test_bad_age(client, age):
    assert client.post("/predict", json={"wine": WINE, "base_price": 800, "wine_age": age}).status_code == 400
