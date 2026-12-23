"""Compare CUSUM and OLS across four simulation settings."""

import numpy as np

import cusum
import linear_regression
from generate_data import generate_data


RR = 100
N = 1000
P = 100
TAU = 0.6
MASTER_SEED = 1

H_MIN = 100
STEP = 10

METHODS = {
    "CUSUM": cusum.detect_change,
    "OLS": linear_regression.detect_change,
}


def print_summary(title, table):
    print(f"\n{title} absolute localization error")
    print("Setting" + "".join(f"{name:>12}" for name in METHODS))
    for setting, row in enumerate(table, start=1):
        print(f"{setting:>7}" + "".join(f"{value:12.2f}" for value in row))


def main():
    rng = np.random.default_rng(MASTER_SEED)
    errors = np.empty((RR, 4, len(METHODS)), dtype=int)

    for r in range(RR):
        print(f"\nRound {r + 1}/{RR}", flush=True)
        for setting in range(1, 5):
            data_seed = rng.integers(0, 2**32)
            X, y, eta = generate_data(
                n=N, p=P, setting=setting, tau=TAU, seed=data_seed
            )

            row = errors[r, setting - 1]
            for j, detect_change in enumerate(METHODS.values()):
                eta_hat = detect_change(X, y, h_min=H_MIN, step=STEP)
                row[j] = abs(eta_hat - eta)

            results = ", ".join(f"{name}={error}" for name, error in zip(METHODS, row))
            print(f"Setting {setting}: {results}", flush=True)

        title = "Running mean" if r + 1 < RR else "Mean"
        print_summary(title, np.mean(errors[: r + 1], axis=0))

    print_summary("Median", np.median(errors, axis=0))


if __name__ == "__main__":
    main()
