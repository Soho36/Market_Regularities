"""Check how often v2 p-values flag true-zero slopes. Synthetic panels and discovery dates only."""

import argparse
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from nq_sessions import ROOT
from run_v2 import design, supported
from simulate_power import SEED, null_panels
from v2_calendar import build_calendar
from v2_stats import LAGS, critical, fit

LEVELS = [.05, .05 / 3, .01, .001]
SHIFTS = 20


def synthetic(reps=60_000, seed=SEED + 1):
    """The registered synthetic design at zero slope, with more panels and stricter levels."""
    rows = []
    for n in (500, 750, 1500):
        for lags in LAGS:
            rng = np.random.default_rng([seed, n, lags])
            stat = np.concatenate([np.abs(np.divide(*null_panels(rng, min(500, reps - i), n, lags)))
                                   for i in range(0, reps, 500)])
            for level in LEVELS:
                normal = NormalDist().inv_cdf(1 - level / 2)
                rows.append(dict(check="synthetic", dates=n, lags=lags, level=level, pairs=reps,
                                 normal=(stat >= normal).mean(),
                                 calibrated=(stat >= critical(level, n // 5, lags)).mean(),
                                 se=sqrt(level * (1 - level) / reps)))
    return rows


def placebo(tests, pairs, shifts=SHIFTS):
    """Move each NQ outcome with its baseline by k matched dates. Predictors keep their dates.

    Any true association is broken, while real tails, persistence and volatility remain."""
    futures = set(tests.loc[tests.source.eq("futures"), "test_id"])
    rows = []
    for test_id, sample in pairs[pairs.test_id.isin(futures)].groupby("test_id"):
        if not supported(sample)[0]:
            continue
        base, x, y, weeks = design(sample.sort_values("day"))
        for j in range(1, shifts + 1):
            k = round(len(y) * j / (shifts + 1))
            try:
                stats = fit(np.roll(base, -k, axis=0), x, np.roll(y, -k), weeks)
            except ValueError:
                continue
            rows.append(dict(test_id=test_id, shift=j, n=len(y),
                             **{f"{kind}_{lag}": stats[f"p_{lag}w{suffix}"] for lag in LAGS
                                for kind, suffix in (("normal", "_normal"), ("calibrated", ""))}))
    return pd.DataFrame(rows)


def summarize(trials):
    """Cluster by symbol and shift: features of one instrument share each shifted outcome."""
    cluster = [trials.test_id.str.split("/").str[2], trials["shift"]]
    rows = []
    for lag in LAGS:
        for level in LEVELS:
            hits = {kind: trials[f"{kind}_{lag}"].le(level) for kind in ("normal", "calibrated")}
            groups = hits["calibrated"].groupby(cluster).mean()
            rows.append(dict(check="placebo", dates=int(trials.n.median()), lags=lag, level=level,
                             pairs=len(trials), normal=hits["normal"].mean(),
                             calibrated=hits["calibrated"].mean(),
                             se=groups.std() / sqrt(len(groups))))
    return rows


def run(folder):
    tests, _, pairs = build_calendar(folder)
    trials = placebo(tests, pairs)
    table = pd.DataFrame(synthetic() + summarize(trials))
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "calibration.csv", index=False)
    print(f"{trials.test_id.nunique()} futures slots x {SHIFTS} shifts")
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    run(parser.parse_args().sessions)
