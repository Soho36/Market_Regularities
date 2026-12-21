"""Prospective power for a full-rank slope, using synthetic data exclusively."""

import numpy as np
import pandas as pd

from nq_sessions import ROOT
from v2_stats import critical, score_se

SEED = 20261215
SLOPES = np.array([0, .01, .03, .05, .10, .15])


def null_panels(rng, size, n, lags=4):
    """Zero-slope estimates and weekly standard errors for size synthetic panels."""
    if n % 5 or n < 50:
        raise ValueError("Expected complete five-day weeks")
    renew = rng.random((size, n)) >= .7
    idx = np.maximum.accumulate(renew * np.arange(n), axis=1)
    x = np.take_along_axis(rng.uniform(-np.sqrt(3), np.sqrt(3), idx.shape), idx, axis=1)
    y = rng.standard_t(5, size=idx.shape) * np.sqrt(3/5)
    y[:, 1:] *= np.sqrt(1 - .1**2)
    for t in range(1, n):
        y[:, t] += .1 * y[:, t-1]
    for matrix in (x, y):
        cube = matrix.reshape(size, -1, 5)
        cube -= cube.mean(axis=1, keepdims=True)
    xx = (x*x).sum(axis=1)
    slope = (x*y).sum(axis=1) / xx
    scores = (x * (y - slope[:, None]*x)).reshape(size, -1, 5).sum(axis=2)
    return slope, score_se(scores, xx, n, 6, lags)


def simulate(n, reps=5000, seed=SEED):
    rng = np.random.default_rng([seed, n])
    # The same calibrated reference as discovery, for n / 5 complete weeks.
    z = np.array([critical(.05 / m, n // 5, 4) for m in (1, 3)])
    counts = np.zeros((len(SLOPES), 2), dtype=int)
    for first in range(0, reps, 250):
        slope, se = null_panels(rng, min(250, reps - first), n)
        # Adding beta*x changes the fitted slope by beta, leaving residuals fixed.
        stat = np.abs(slope[:, None] + SLOPES) / se[:, None]
        counts += (stat[:, :, None] >= z).sum(axis=0)
    rate = counts / reps
    mc = np.sqrt(rate*(1-rate)/reps)
    return pd.DataFrame(dict(dates=n, reps=reps, slope=SLOPES, single=rate[:, 0],
                             mc_single=mc[:, 0], first_of_three=rate[:, 1], mc_three=mc[:, 1]))


if __name__ == "__main__":
    table = pd.concat([simulate(n) for n in (500, 750, 1500)], ignore_index=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    table.to_csv(ROOT / "power.csv", index=False)
    print(table.to_string(index=False))
