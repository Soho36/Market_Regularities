"""Paired Brier comparison with whole-week circular block uncertainty."""

import numpy as np
import pandas as pd

from discovery_stats import block_weights
from v3_design import weeks

MIN_GAIN = 1.0
REPS = 9_999
SEED = 410920


def bounds(base, joint, reps=REPS):
    """Both arrays hold weekly sums of loss, with a column per experiment."""
    base, joint = np.asarray(base, float), np.asarray(joint, float)
    if (base.ndim != 2 or base.shape != joint.shape or len(base) < 52 or
            not np.isfinite(base).all() or not np.isfinite(joint).all()
            or np.min(base) < 0 or np.min(joint) < 0):
        raise ValueError("Invalid weekly losses")
    n = len(base)
    output = []
    for length in (4, 8):
        rng = np.random.default_rng(SEED + length)
        starts = rng.integers(n, size=(reps, (n + length - 1) // length))
        weights = block_weights(starts, n, length).astype(float)
        den = weights @ base
        if np.any(den <= 0):
            raise ValueError("Undefined resampled skill")
        gains = 100 * ((weights @ (base - joint)) / den)
        output.append(np.quantile(gains, .05, axis=0))
    return output


def decision(gain, positive, beats_climate, low4, low8):
    detect = (low4 > 0) & (low8 > 0)
    return detect, detect & (gain >= MIN_GAIN) & (positive >= 5) & beats_climate


def metrics(f):
    b = f.loss_nq.mean()
    if b <= 0:
        raise ValueError("Undefined relative Brier gain")
    return dict(days=f.day.nunique(), rows=len(f), event_rate=f.y.mean(),
                median_ticks=f.threshold_ticks.median(), floor_rate=f.floor_bound.mean(),
                brier_climate=f.loss_climate.mean(), brier_nq=b, brier_joint=f.loss_joint.mean(),
                gain_pct=100 * (1 - f.loss_joint.mean() / b))


def score(forecasts, h):
    """Summarize paired predictions. Keep the two models on identical observations."""
    f = forecasts.copy()
    if (f.empty or f.duplicated(["day", "slot"]).any() or not f.y.isin([0, 1]).all()
            or not f.day.is_monotonic_increasing or set(f.day.dt.year) != set(range(2012, 2019))):
        raise ValueError("Invalid evaluation rows")
    for model in ("climate", "nq", "joint"):
        p = f["p_" + model]
        if not p.between(0, 1).all():
            raise ValueError("Invalid probabilities")
        f["loss_" + model] = (p - f.y)**2
    annual = []
    for year, fold in f.groupby(f.day.dt.year):
        annual.append(dict(year=year, train_days=fold.train_days.iloc[0],
                           train_rows=fold.train_rows.iloc[0], **metrics(fold)))
    annual = pd.DataFrame(annual)
    s = metrics(f)
    week = weeks(f.day)
    base = np.bincount(week, weights=f.loss_nq)
    joint = np.bincount(week, weights=f.loss_joint)
    (low4,), (low8,) = bounds(base[:, None], joint[:, None])
    positive = int(annual.gain_pct.gt(0).sum())
    detect, advance = decision(s["gain_pct"], positive, s["brier_nq"] < s["brier_climate"], low4, low8)
    s.update(horizon=h, positive_years=positive, lower4_pct=low4, lower8_pct=low8,
             weeks=len(base), detect=bool(detect), advance=bool(advance))
    calibration = []
    for name, p in [("NQ", f.p_nq), ("NQ+ES+YM", f.p_joint)]:
        bins = np.minimum(np.floor(p * 10), 9)
        for i in range(10):
            keep = bins == i
            calibration.append(dict(model=name, bin=f"{i*10}–{i*10+10}%", rows=keep.sum(),
                                    mean_probability=p[keep].mean(), event_rate=f.y[keep].mean()))
    return s, annual, pd.DataFrame(calibration)
