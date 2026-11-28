"""Trainer and evaluation. Run:  python -m ml.train"""
import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from ml.data import NAMES, clean_data, load_data, oversample

S = config.SEED


def regressors():
    return {
        "Baseline (median)": DummyRegressor(strategy="median"),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=S),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.03,
                                                       max_depth=3, subsample=0.8, random_state=S),
        "Neural Network": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=2000, random_state=S)),
    }


def classifiers():
    return {
        "Baseline (always not good)": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=S),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                                        max_depth=2, random_state=S),
        "Neural Network": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=2000, random_state=S)),
    }


def class_scores(y, p):
    return {"f1": f1_score(y, p, zero_division=0),
            "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
            "accuracy": accuracy_score(y, p)}


def train_all(save=True):
    raw = load_data()
    df = clean_data(raw)
    X, y = df[NAMES].to_numpy(), df["quality"].to_numpy()
    good = (y >= config.GOOD_THRESHOLD).astype(int)
    tr, te = train_test_split(np.arange(len(y)), test_size=config.TEST_SIZE, random_state=S, stratify=good)

    # Regression: choose the model by cross-validation on training data only
    reg_rows, reg_models = [], {}
    folds = KFold(config.CV_FOLDS, shuffle=True, random_state=S)
    for name, model in regressors().items():
        cv = []
        for a, b in folds.split(tr):
            model.fit(X[tr[a]], y[tr[a]])
            cv.append(mean_absolute_error(y[tr[b]], model.predict(X[tr[b]])))
        model.fit(X[tr], y[tr])
        p = model.predict(X[te])
        reg_models[name] = model
        reg_rows.append({"model": name, "cv_mae": np.mean(cv), "cv_std": np.std(cv),
                         "mae": mean_absolute_error(y[te], p),
                         "rmse": mean_squared_error(y[te], p) ** 0.5, "r2": r2_score(y[te], p),
                         "within_one": np.mean(np.abs(np.round(p) - y[te]) <= 1)})

    # Classification: compare unbalanced and balanced training
    clf_rows, clf_models, matrices = [], {}, {}
    strat = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=S)
    for balanced in (False, True):
        for name, model in classifiers().items():
            if balanced and name.startswith("Baseline"):
                continue
            cv = []
            for a, b in strat.split(tr, good[tr]):
                Xa, ya = X[tr[a]], good[tr[a]]
                if balanced:
                    Xa, ya = oversample(Xa, ya)   # inside the fold: no leakage
                model.fit(Xa, ya)
                cv.append(f1_score(good[tr[b]], model.predict(X[tr[b]]), zero_division=0))
            Xa, ya = oversample(X[tr], good[tr]) if balanced else (X[tr], good[tr])
            model.fit(Xa, ya)
            p = model.predict(X[te])
            clf_rows.append({"model": name, "balanced": balanced, "cv_f1": np.mean(cv),
                             **class_scores(good[te], p)})
            key = f"{name}|{balanced}"
            clf_models[key] = model
            matrices[key] = confusion_matrix(good[te], p).tolist()

    best_reg = min(reg_rows[1:], key=lambda r: r["cv_mae"])["model"]
    best_row = max(clf_rows[1:], key=lambda r: r["cv_f1"])
    best_key = f"{best_row['model']}|{best_row['balanced']}"

    # External (model-agnostic) explanation: permutation importance on the test set
    importance = {}
    for name, model in reg_models.items():
        if name.startswith("Baseline"):
            continue
        r = permutation_importance(model, X[te], y[te], n_repeats=30, random_state=S,
                                   scoring="neg_mean_absolute_error")
        importance[name] = sorted(({"feature": f, "value": float(v), "std": float(s)} for f, v, s in
                                   zip(NAMES, r.importances_mean, r.importances_std)),
                                  key=lambda d: -d["value"])

    quality_counts = df["quality"].value_counts().sort_index()
    n_good = int(good[tr].sum())
    report = {
        "data": {"raw_rows": len(raw), "clean_rows": len(df), "duplicates": len(raw) - len(df),
                 "train": len(tr), "test": len(te),
                 "quality": {str(k): int(v) for k, v in quality_counts.items()},
                 "before": [len(tr) - n_good, n_good], "after": [len(tr) - n_good] * 2,
                 "correlation": {f: float(np.corrcoef(df[f], y)[0, 1]) for f in NAMES},
                 "by_quality": {f: df.groupby("quality")[f].mean().round(4).tolist() for f in NAMES}},
        "regression": reg_rows, "classification": clf_rows, "matrices": matrices,
        "best_regressor": best_reg, "best_classifier": best_key, "importance": importance,
        "defaults": df[NAMES].median().round(4).to_dict(),
        "train_range": {f: [float(X[tr, i].min()), float(X[tr, i].max())] for i, f in enumerate(NAMES)},
    }
    rng = np.random.default_rng(S)
    bundle = {"regressor": reg_models[best_reg], "classifier": clf_models[best_key], "report": report,
              "background": X[rng.choice(tr, config.SHAP_BACKGROUND, replace=False)],
              "sklearn": sklearn.__version__, "version": config.MODEL_VERSION}
    if save:
        config.MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(bundle, config.MODEL_PATH)
    return bundle


if __name__ == "__main__":
    rep = train_all()["report"]
    for row in rep["regression"] + rep["classification"]:
        print({k: round(float(v), 3) if isinstance(v, float) else v for k, v in row.items()})
    print("Best:", rep["best_regressor"], rep["best_classifier"])
    for n, v in rep["importance"].items():
        print(n, [(d["feature"], round(d["value"], 3)) for d in v[:4]])
