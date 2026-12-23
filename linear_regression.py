"""Locate one change in a linear conditional mean using ordinary least squares."""

import numpy as np
from sklearn.linear_model import LinearRegression


def segment_rss(X, y):
    """Return the minimum residual sum of squares on the supplied segment.

    For one-based indices a through b, inclusive, pass X[a-1:b] and y[a-1:b].
    RSS(a, b) is the minimum of sum((y[i] - intercept - X[i] @ beta)**2)
    over the intercept and slopes, summing over Python indices i in range(a-1, b).
    """
    model = LinearRegression(fit_intercept=True)
    model.fit(X, y)
    return np.sum((y - model.predict(X)) ** 2)


def detect_change(X, y, h_min=100, step=1):
    """Minimize RSS(1, t) + RSS(t+1, n), fitting each segment independently."""
    n = len(y)
    if h_min < 1 or 2 * h_min > n or step < 1:
        raise ValueError("Require 1 <= h_min <= n/2 and step >= 1.")

    def loss(t):
        left = segment_rss(X[:t], y[:t])
        right = segment_rss(X[t:], y[t:])
        return left + right

    candidates = range(h_min, n - h_min + 1, step)
    return min(candidates, key=loss)
