"""One continuous predictor added to a matched NQ model."""

from math import erfc, sqrt

import numpy as np


def score_se(weekly, xx, n, k, lags):
    """Bartlett HAC sandwich for one partial regression coefficient, last axis = weeks."""
    meat = (weekly ** 2).sum(axis=-1)
    for lag in range(1, lags + 1):
        product = (weekly[..., lag:] * weekly[..., :-lag]).sum(axis=-1)
        meat += 2 * (1 - lag / (lags + 1)) * product
    return np.sqrt(np.maximum(meat, 0) * n / (n-k)) / xx


def fit(base, x, y, weeks):
    """Return conditional slope and weekly score diagnostics for the full sample."""
    n, p = base.shape
    coeff, _, rank, _ = np.linalg.lstsq(base, np.column_stack((x, y)), rcond=None)
    rx, ry = (np.column_stack((x, y)) - base @ coeff).T
    xx = rx @ rx
    if rank != p or xx < 1e-10 or n <= p + 1:
        raise ValueError("singular")
    slope = rx @ ry / xx
    scores = np.bincount(weeks - weeks.min(), weights=rx * (ry - slope * rx))
    out = dict(slope=slope)
    for lag in (4, 8):
        se = score_se(scores, xx, n, p + 1, lag)
        if not (np.isfinite(se) and se > 0):
            raise ValueError("invalid_se")
        out[f"se_{lag}w"] = se
        out[f"p_{lag}w"] = erfc(abs(slope / se) / sqrt(2))
    out.update(lo=slope - 1.96 * out["se_4w"], hi=slope + 1.96 * out["se_4w"])
    return out


def forecasts(base, x, y, years):
    """Fit on prior years only. Test-year slopes never enter predictions."""
    extended = np.column_stack((base, x))
    folds = []
    for year in np.unique(years):
        train, test = years < year, years == year
        if train.sum() < 200 or test.sum() < 30:
            continue
        model, _, rank, _ = np.linalg.lstsq(extended[train], y[train], rcond=None)
        if rank != extended.shape[1]:
            continue
        reference = np.linalg.lstsq(base[train], y[train], rcond=None)[0]
        observed, _, test_rank, _ = np.linalg.lstsq(extended[test], y[test], rcond=None)
        folds.append(dict(year=year, training=train.sum(), evaluated=test.sum(),
                          trained_slope=model[-1],
                          annual_slope=observed[-1] if test_rank == rank else np.nan,
                          baseline_sse=np.sum((y[test] - base[test] @ reference) ** 2),
                          extended_sse=np.sum((y[test] - extended[test] @ model) ** 2)))
    return folds
