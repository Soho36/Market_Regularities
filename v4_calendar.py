"""V4 two-sided NQ movement events and information available five minutes earlier."""

import numpy as np
import pandas as pd

from v3_features import Audit, START, STOP

HORIZONS = (15, 30, 60)
TICK, FLOOR_TICKS = .25, 20
FIRST, CLOSE, GAP, WINDOW = 30, 390, 5, 15
EPS = 1e-8
METRICS = ("log_rv15", "log_range15", "abs_ret15", "log_volume15", "log_rv_today",
           "log_rv_prev", "log_rv5")
NQ_FEATURES = ["log_distance", "log_distance_ratio"] + [f"NQ_{m}" for m in METRICS]
EXTRA_FEATURES = [f"{s}_{m}" for s in ("ES", "YM") for m in (*METRICS, "divergence")]


def _prior(values, size, limit, reduce):
    """Reduce the most recent valid values strictly before each scheduled day."""
    valid = np.flatnonzero(np.isfinite(values))
    count = np.searchsorted(valid, np.arange(len(values)), side="left")
    days = np.flatnonzero(count >= size)
    days = days[days - valid[count[days] - size] <= limit]
    indices = valid[count[days, None] - np.arange(1, size + 1)]
    out = np.full(len(values), np.nan)
    out[days] = reduce(values[indices], axis=1)
    return out


def _events(nq, offsets, h):
    """Only historical excursions enter the distance. Current prices label the event."""
    shape = (len(nq), len(offsets), h)
    high = nq[:, FIRST:, 1].reshape(shape).max(axis=2)
    low = nq[:, FIRST:, 2].reshape(shape).min(axis=2)
    origin = nq[:, offsets, 0]
    excursion = np.maximum(high - origin, origin - low)
    typical = np.column_stack([_prior(x, 60, 90, np.median) for x in (excursion / origin).T])
    price = nq[:, offsets - GAP - 1, 3]
    # Suppress floating point noise at integral ticks before rounding upward.
    raw_ticks = np.ceil(np.round(price * typical / TICK, 10))
    ticks = np.maximum(FLOOR_TICKS, raw_ticks)
    distance = ticks * TICK / price
    valid = np.isfinite(ticks) & np.isfinite(excursion)
    return {
        "threshold_ticks": ticks,
        "floor_bound": np.where(np.isfinite(raw_ticks), raw_ticks <= FLOOR_TICKS, np.nan),
        "excursion_ticks": excursion / TICK,
        "y": np.where(valid, excursion >= ticks * TICK, np.nan),
        "log_distance": np.log(distance),
        "log_distance_ratio": np.log(distance / np.maximum(typical, EPS)),
    }


def _log_vol(variance):
    return np.log(np.maximum(np.sqrt(variance), EPS))


def _market(bars, offsets):
    """Reset returns at each session and at the start of each short window."""
    end = offsets - GAP
    start = end - WINDOW
    window = bars[:, start[:, None] + np.arange(WINDOW)]
    o = window[:, :, 0, 0]
    c = window[:, :, :, 3]
    ret = np.log(c[:, :, -1] / o)
    width = np.log(window[:, :, :, 1].max(axis=2) / window[:, :, :, 2].min(axis=2))
    first = np.log(c[:, :, 0] / o)
    short = first**2 + (np.log(c[:, :, 1:] / c[:, :, :-1])**2).sum(axis=2)

    close = bars[:, :, 3]
    reference = np.column_stack((bars[:, 0, 0], close[:, :-1]))
    running = np.cumsum(np.log(close / reference)**2, axis=1)
    full = running[:, -1]
    previous = np.r_[np.nan, full[:-1]]
    trailing = _prior(full, 5, 10, np.mean)
    features = {
        "log_rv15": _log_vol(short),
        "log_range15": np.log(np.maximum(width, EPS)),
        "abs_ret15": np.abs(ret),
        "log_volume15": np.log(window[:, :, :, 4].sum(axis=2)),
        "log_rv_today": _log_vol(running[:, end - 1]),
        "log_rv_prev": np.broadcast_to(_log_vol(previous)[:, None], ret.shape),
        "log_rv5": np.broadcast_to(_log_vol(trailing)[:, None], ret.shape),
    }
    return features, ret


def build(audit: Audit, h: int) -> pd.DataFrame:
    """Preserve every scheduled slot and each market's independent missing history."""
    if not isinstance(h, (int, np.integer)) or h not in HORIZONS:
        raise ValueError("Expected 15, 30 or 60 minutes")
    days = audit.days
    if (days.empty or days.hasnans or not days.is_unique or not days.is_monotonic_increasing
            or days.min() < START or days.max() >= STOP):
        raise ValueError("Invalid discovery days")
    local = audit.opens.tz_convert("America/New_York")
    if (len(local) != len(days) or not (audit.opens.normalize() == days).all() or not (local.hour == 9).all()
            or not (local.minute == 30).all() or not local.equals(local.floor("min"))):
        raise ValueError("Misaligned session opens")
    offsets = np.arange(FIRST, CLOSE, h)
    slots = np.tile(np.arange(len(offsets)), len(days))
    cutoff = audit.opens.repeat(len(offsets)) + pd.to_timedelta(offsets[slots], unit="min")
    clock = dict(day=days.repeat(len(offsets)), slot=slots, cutoff=cutoff,
                 available_at=cutoff - pd.Timedelta(minutes=GAP),
                 end=cutoff + pd.Timedelta(minutes=int(h)))
    values = _events(audit.bars["NQ"], offsets, h)
    returns = {}
    for symbol in ("NQ", "ES", "YM"):
        features, returns[symbol] = _market(audit.bars[symbol], offsets)
        if symbol != "NQ":
            features["divergence"] = np.abs(returns[symbol] - returns["NQ"])
        values.update({f"{symbol}_{name}": v for name, v in features.items()})
    return pd.DataFrame({**clock, **{name: v.ravel() for name, v in values.items()}})
