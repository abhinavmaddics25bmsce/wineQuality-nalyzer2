"""Explainable AI: exact Shapley values (the method behind SHAP), written with NumPy.
It treats the model as a black box: it only calls predict(), so it works for any model.

For each feature: average change in the prediction when that feature's real value is
added to every possible group of the other features. Absent features take their values
from a sample of training wines.
"""
from math import factorial
import numpy as np


def shapley_values(predict, x, background):
    x, bg = np.asarray(x, float), np.asarray(background, float)
    n, m = len(x), len(bg)
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)   # all 2^n groups
    rows = np.where(masks[:, None, :], x, bg[None, :, :]).reshape(-1, n)
    value = predict(rows).reshape(2 ** n, m).mean(axis=1)
    size = masks.sum(axis=1)
    weight = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        without = np.flatnonzero(~masks[:, i])
        phi[i] = np.sum(weight[size[without]] * (value[without + (1 << i)] - value[without]))
    return float(value[0]), phi
