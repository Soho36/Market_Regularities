"""Weekday-balanced contrasts and joint circular block resampling for the NQ study."""

import numpy as np
import pandas as pd

REPLICATES = 99_999
SEED = 20261215
DAYS = (2, 3, 4)
TAILS = ("high", "low")


def rates(rows, annual=False):
    """The baseline includes the middle. An empty weekday makes a rate undefined."""
    keys = ["test_id", "year"] if annual else ["test_id"]
    work = rows.assign(weekday=rows.cutoff.dt.day_of_week, year=rows.cutoff.dt.year)
    if not work.weekday.isin(DAYS).all() or not work.bucket.isin([*TAILS, "middle"]).all():
        raise ValueError("Unexpected weekday or bucket")
    work = work.assign(
        high=work.up.where(work.bucket.eq("high")),
        low=work.up.where(work.bucket.eq("low")),
        baseline=work.up,
    )
    columns = ["baseline", *TAILS]
    daily = work.groupby(keys + ["weekday"])[columns].agg(["count", "sum", "mean"])
    daily.columns = [f"{name}_{stat}" for name, stat in daily.columns]
    out = pd.DataFrame(index=daily.groupby(keys).size().index)
    for name in columns:
        out[f"{name}_n"] = daily[f"{name}_count"].groupby(keys).sum()
        out[f"{name}_rate"] = daily[f"{name}_mean"].unstack("weekday").reindex(
            columns=DAYS
        ).mean(axis=1, skipna=False)
    out["delta_pp"] = 100 * (out.high_rate - out.low_rate)
    return out, daily.reset_index()


def holm(p_values):
    """Adjust over all slots, assigning 1 before adjustment to untested slots."""
    p = np.asarray(p_values, dtype=float)
    p = np.where(np.isnan(p), 1.0, p)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-value")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def week_counts(rows, ids):
    """Calendar weeks x tests x tails x weekdays x (up counts, total counts)."""
    monday = rows.cutoff - pd.to_timedelta(rows.cutoff.dt.day_of_week, unit="D")
    weeks = (monday - monday.min()).dt.days // 7
    result = np.zeros((weeks.max() + 1, len(ids), 2, 3, 2), dtype=np.float32)
    keep = rows.bucket.ne("middle")
    test_idx = ids.get_indexer(rows.test_id[keep])
    if (test_idx < 0).any():
        raise ValueError("Unregistered test")
    keys = (weeks[keep].to_numpy(), test_idx, rows.bucket[keep].eq("low").to_numpy(int),
            rows.cutoff[keep].dt.day_of_week.to_numpy() - 2)
    result[keys] = np.column_stack((rows.up[keep], np.ones(keep.sum())))
    if result[..., 1].sum() != keep.sum():
        raise ValueError("Duplicate day within a test")
    return result


def block_weights(starts, n_weeks, length):
    """Count sampled weeks, wrapping at both ends and trimming the final block."""
    n = len(starts)
    offset = np.arange(n)[:, None] * n_weeks
    full, extra = divmod(n_weeks, length)
    counts = np.bincount((starts[:, :full] + offset).ravel(), minlength=n * n_weeks)
    counts = counts.reshape(n, n_weeks)
    weights = np.zeros_like(counts, dtype=np.float32)
    for j in range(length):
        weights += np.roll(counts, j, axis=1)
    for j in range(extra):
        weights[np.arange(n), (starts[:, -1] + j) % n_weeks] += 1
    return weights


def contrasts(counts):
    """Compute high minus low in percentage points for every sample and test."""
    with np.errstate(divide="ignore", invalid="ignore"):
        means = (counts[..., 0].astype(float) / counts[..., 1]).mean(axis=-1)
    return 100 * (means[..., 0] - means[..., 1])


def summarize_draws(draws, observed):
    valid = np.isfinite(draws)
    undefined = 1 - valid.mean()
    extreme = np.abs(draws - observed) >= abs(observed)
    p = (1 + np.count_nonzero(extreme | ~valid)) / (len(draws) + 1)
    if undefined > 0.05 + 1e-12:
        return np.nan, np.nan, 1.0, undefined
    lo, hi = np.quantile(draws[valid], [0.025, 0.975])
    return lo, hi, p, undefined


def bootstrap(counts, observed, length, replicates=REPLICATES, seed=SEED):
    """Share draws across all tests. Work in batches to bound temporary memory."""
    n_weeks, n_tests = counts.shape[:2]
    np.testing.assert_allclose(contrasts(counts.sum(axis=0)), observed, atol=1e-10)
    rng = np.random.default_rng(seed)
    n_blocks = (n_weeks + length - 1) // length
    # Counts are small integers, exactly representable in float32. Ratios use float64.
    weekly = counts.reshape(n_weeks, -1)
    draws = np.empty((n_tests, replicates))
    for start in range(0, replicates, 1024):
        size = min(1024, replicates - start)
        starts = rng.integers(n_weeks, size=(size, n_blocks))
        weighted = block_weights(starts, n_weeks, length) @ weekly
        draws[:, start:start+size] = contrasts(weighted.reshape(size, n_tests, 2, 3, 2)).T
    metrics = [summarize_draws(x, y) for x, y in zip(draws, observed, strict=True)]
    return pd.DataFrame(metrics, index=observed.index, columns=[
        f"ci_low_pp_{length}w", f"ci_high_pp_{length}w", f"p_{length}w", f"undefined_{length}w",
    ])
