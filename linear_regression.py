"""Locate one change in a linear conditional mean using ordinary least squares."""

import numpy as np
from sklearn.linear_model import LinearRegression


def segment_rss(X, y):
    """Fit a linear regression with an intercept and return its residual sum of squares."""
    model = LinearRegression()
    model.fit(X, y)
    return np.sum((y - model.predict(X)) ** 2)


def detect_change(X, y, h_min=100, step=10):
    """Return the split minimizing the combined residual sum of squares."""
    n = len(y)
    if h_min < 1 or 2 * h_min > n or step < 1:
        raise ValueError("Require 1 <= h_min <= n/2 and step >= 1.")

    def loss(t):
        left = segment_rss(X[:t], y[:t])
        right = segment_rss(X[t:], y[t:])
        return left + right

    candidates = range(h_min, n - h_min + 1, step)
    return min(candidates, key=loss)
