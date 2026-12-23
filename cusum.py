"""Locate one change in the marginal mean of y."""

import numpy as np


def detect_change(X, y, h_min=100, step=1):
    """Maximize absolute CUSUM over all admissible splits by default. X is unused."""
    y = np.asarray(y)
    n = len(y)
    if h_min < 1 or 2 * h_min > n or step < 1:
        raise ValueError("Require 1 <= h_min <= n/2 and step >= 1.")

    def cusum(t):
        difference = y[:t].mean() - y[t:].mean()
        return np.sqrt(t * (n - t) / n) * abs(difference)

    candidates = range(h_min, n - h_min + 1, step)
    return max(candidates, key=cusum)
