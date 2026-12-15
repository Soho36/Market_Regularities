"""Source-only v1 feature calculations. No target dates or outcomes enter this module."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

PRICES = ["open", "high", "low", "close"]


def regular_bars(frame):
    """Preserve empty scheduled slots and detect rolls before skipping nonregular days."""
    if frame.empty or frame[["dataset", "symbol"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Expected one feed and symbol")
    frame = frame.sort_values("source_day").copy()
    days = frame.source_day
    if (str(days.dt.tz) != "UTC" or not days.eq(days.dt.normalize()).all()
            or not days.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()):
        raise ValueError("The UTC grid must have one row per calendar date")
    previous = frame.instrument_id.ffill().shift()
    changed = (frame.instrument_id.notna() & previous.notna()
               & frame.instrument_id.ne(previous) & frame.dataset.eq("GLBX.MDP3"))
    switch = changed | frame.contract_changed.eq(True)
    frame["segment"] = switch.cumsum()
    frame["usable"] = (frame.status.eq("ok") & ~switch & frame.instrument_id.notna()
                       & np.isfinite(frame[PRICES]).all(axis=1))
    return frame.loc[frame.day_type.eq("regular")].reset_index(drop=True)


def raw_feature(bars, feature, w, required):
    """A window always ends at the current position. Return NaN for unusable windows."""
    extra = int(feature in {"log_return", "mean_distance", "channel_position"})
    if w < 1 or required != w + extra:
        raise ValueError("Lookback disagrees with the registered formula")
    values = np.full(len(bars), np.nan)
    if len(bars) < required:
        return values

    valid = sliding_window_view(bars.usable.to_numpy(bool), required).all(axis=1)
    segment = bars.segment.to_numpy()
    valid &= segment[required - 1:] == segment[:len(valid)]
    # Only complete windows contribute to expressions, including a capped streak.
    o, h, l, c = (sliding_window_view(bars[col].to_numpy(float), required)[valid]
                  for col in PRICES)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if feature == "log_return":
            value = np.where((c[:, 0] > 0) & (c[:, -1] > 0),
                             np.log(c[:, -1] / c[:, 0]), np.nan)
        elif feature == "mean_range":
            ranges = np.where((l > 0) & (h > 0), np.log(h / l), np.nan)
            value = ranges.mean(axis=1)
        elif feature == "mean_distance":
            mean = c[:, :-1].mean(axis=1)
            value = np.where(mean > 0, c[:, -1] / mean - 1, np.nan)
        elif feature == "channel_position":
            bottom = l[:, :-1].min(axis=1)
            width = h[:, :-1].max(axis=1) - bottom
            value = np.where(width > 0, (c[:, -1] - bottom) / width, np.nan)
        elif feature == "signed_streak":
            sign = np.sign(c - o)
            same = sign[:, ::-1] == sign[:, -1:]
            value = sign[:, -1] * same.cumprod(axis=1).sum(axis=1)
        else:
            if w != 1:
                raise ValueError("Candle shape requires one bar")
            numerator = {
                "body": np.abs(c - o),
                "upper_wick": h - np.maximum(o, c),
                "lower_wick": np.minimum(o, c) - l,
                "close_location": c - l,
            }[feature]
            value = np.where(h > l, numerator / (h - l), np.nan).ravel()
    values[np.flatnonzero(valid) + required - 1] = np.where(np.isfinite(value), value, np.nan)
    return values


def past_percentiles(values, history, limit):
    """Midrank against the latest history finite observations in the prior limit slots."""
    if not 0 < history <= limit:
        raise ValueError("Require 0 < history <= limit")
    values = np.asarray(values, dtype=float)
    ranks = np.full(len(values), np.nan)
    positions = np.flatnonzero(np.isfinite(values))
    if len(positions) <= history:
        return ranks
    windows = sliding_window_view(positions, history + 1)
    windows = windows[windows[:, -1] - windows[:, 0] <= limit]
    current = windows[:, -1]
    reference = values[windows[:, :-1]]
    today = values[current, None]
    ranks[current] = ((reference < today).sum(axis=1)
                      + 0.5 * (reference == today).sum(axis=1)) / history
    return ranks


def calculate(frame, tests, plan):
    """One row per registered test and scheduled regular source day, before alignment."""
    bars = regular_bars(frame)
    results = []
    tail = plan["tail_fraction"]
    for test in tests.itertuples(index=False):
        values = raw_feature(bars, test.feature, test.window, test.required_bars)
        rank = past_percentiles(values, plan["history_values"], plan["history_limit"])
        bucket = np.select(
            [np.isnan(values), np.isnan(rank), rank <= tail, rank >= 1 - tail],
            ["undefined", "no_history", "low", "high"], default="middle",
        )
        results.append(pd.DataFrame(dict(
            test_id=test.test_id, source_day=bars.source_day, available_at=bars.available_at,
            value=values, percentile=rank, bucket=bucket,
        )))
    return pd.concat(results, ignore_index=True)
