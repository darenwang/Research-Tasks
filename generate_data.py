"""Simulate a single change in the conditional distribution of y given X."""

import numpy as np


def generate_data(n=1000, p=100, setting=1, tau=0.6, kappa=0.4, seed=None):
    """Return X of shape (n, p), y of shape (n,), and the split index eta.

    X has independent standard normal entries. Given X, y is Gaussian.
    In settings 1, 2 and 4, the pre-change mean is X[:, 0] + X[:, 1].
    The pre-change variance is 1 in settings 1 and 4 and 1 + X[:, 2] ** 2
    in setting 2.
    In setting 3, the conditional mean is always zero and the pre-change
    conditional variance is X[:, 2] ** 2.
    The following increments apply to rows eta onward, using zero-based indices.

    Setting    Mean increment             Variance increment
       1       kappa * X[:, 2]            0
       2       kappa * X[:, 2]            kappa * X[:, 2] ** 2
       3       0                          kappa * X[:, 2] ** 2
       4       kappa * X[:, 2] * X[:, 3]  0

    tau is the fraction of observations before the change, rounded to the
    nearest observation. With kappa=0, eta is only a nominal split.
    Reuse an integer seed to compare settings with the same X and noise.
    """
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer of at least 2.")
    if not isinstance(p, (int, np.integer)) or p < 4:
        raise ValueError("p must be an integer of at least 4.")
    if setting not in (1, 2, 3, 4):
        raise ValueError("setting must be 1, 2, 3, or 4.")
    if not 0 < tau < 1:
        raise ValueError("tau must be strictly between 0 and 1.")
    eta = round(n * tau)
    if not 0 < eta < n:
        raise ValueError("tau must leave at least one observation on each side.")
    if not np.isfinite(kappa) or kappa < 0:
        raise ValueError("kappa must be finite and nonnegative.")

    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    noise = rng.standard_normal(n)

    if setting == 3:
        y = np.abs(X[:, 2]) * noise
        y[eta:] *= np.sqrt(1 + kappa)
        return X, y, eta

    mean = X[:, 0] + X[:, 1]
    post = X[eta:]

    if setting == 1:
        mean[eta:] += kappa * post[:, 2]
    elif setting == 2:
        mean[eta:] += kappa * post[:, 2]
        variance = 1 + X[:, 2] ** 2
        variance[eta:] += kappa * post[:, 2] ** 2
        noise *= np.sqrt(variance)
    elif setting == 4:
        mean[eta:] += kappa * post[:, 2] * post[:, 3]

    return X, mean + noise, eta
