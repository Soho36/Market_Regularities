"""One continuous predictor added to a matched NQ model."""

from math import erfc, exp, lgamma, log, log1p, sqrt

import numpy as np

LAGS = (4, 8)


def incomplete_beta(a, b, x):
    """Regularized I_x(a, b) by Lentz's continued fraction."""
    if not 0 <= x <= 1:
        raise ValueError("x outside [0, 1]")
    if x in (0, 1):
        return float(x)
    if x > (a + 1) / (a + b + 2):
        return 1 - incomplete_beta(b, a, 1 - x)
    front = exp(a * log(x) + b * log1p(-x) + lgamma(a + b) - lgamma(a) - lgamma(b)) / a
    f, c, d = 1., 1., 0.
    for i in range(2001):
        m = i // 2
        if i == 0:
            step = 1.
        elif i % 2:
            step = -(a + m) * (a + b + m) * x / ((a + 2*m) * (a + 2*m + 1))
        else:
            step = m * (b - m) * x / ((a + 2*m - 1) * (a + 2*m))
        d = 1 + step * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + step / c
        c = c if abs(c) > 1e-300 else 1e-300
        f *= c * d
        if abs(1 - c*d) < 1e-15:
            return front * (f - 1)
    raise ArithmeticError("Incomplete beta did not converge")


def student_p(stat, df):
    """Two-sided Student t tail probability for real df > 0."""
    return incomplete_beta(df / 2, .5, df / (df + stat * stat))


def fixed_b(weeks, lags):
    """Fixed-b moments of the weekly Bartlett variance for white-noise scores.

    The estimate averages mean * chi2(df) / df: demeaning shrinks it by mean and
    the kernel uses about df independent pieces. A t ratio then follows
    t(df) / sqrt(mean) approximately (Kiefer and Vogelsang 2005; Sun 2014)."""
    weights = 1 - np.arange(1, lags + 1) / (lags + 1)
    b = (lags + 1) / weeks
    mean = 1 - b + b * b / 3
    return mean, mean * mean * weeks / (1 + 2 * (weights ** 2).sum())


def pvalue(stat, weeks, lags):
    mean, df = fixed_b(weeks, lags)
    return student_p(stat * sqrt(mean), df)


def critical(alpha, weeks, lags):
    """Smallest |t| with calibrated two-sided p-value at most alpha."""
    lo, hi = 0., 60.
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pvalue(mid, weeks, lags) > alpha else (lo, mid)
    return hi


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
    out = dict(slope=slope, weeks=len(scores))
    for lag in LAGS:
        se = score_se(scores, xx, n, p + 1, lag)
        if not (np.isfinite(se) and se > 0):
            raise ValueError("invalid_se")
        out[f"se_{lag}w"] = se
        out[f"p_{lag}w"] = pvalue(slope / se, len(scores), lag)
        out[f"p_{lag}w_normal"] = erfc(abs(slope / se) / sqrt(2))
    half = critical(.05, len(scores), 4) * out["se_4w"]
    out.update(lo=slope - half, hi=slope + half)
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
