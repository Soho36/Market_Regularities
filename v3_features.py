"""V3 discovery calendar and within-slot ranks from audited, single-contract minutes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from features import past_percentiles

START = pd.Timestamp("2010-06-07", tz="UTC")
STOP = pd.Timestamp("2019-01-01", tz="UTC")
SYMBOLS = ("NQ", "ES", "YM", "RTY")
HORIZONS = (5, 15, 30, 60)
OHLCV = ["open", "high", "low", "close", "volume"]
HISTORY, LIMIT = 60, 90
WINDOW, BUFFER = 15, 5
FIRST, CLOSE = 30, 390


@dataclass
class Audit:
    days: pd.DatetimeIndex
    opens: pd.DatetimeIndex
    # Each array contains scheduled days × 390 minutes × OHLCV. Gaps are all NaN.
    bars: dict[str, np.ndarray]


def _grid(folder):
    columns = ["symbol", "day", "market_open", "contract", "status"]
    grid = pd.read_csv(folder / "audit.csv", usecols=columns)
    for name in ("day", "market_open"):
        grid[name] = pd.to_datetime(grid[name], utc=True)
    if (grid.empty or grid[["day", "market_open", "status"]].isna().any().any()
            or grid.day.min() < START or grid.day.max() >= STOP
            or set(grid.symbol) != set(SYMBOLS) or grid.duplicated(["symbol", "day"]).any()):
        raise ValueError("Invalid discovery session grid")
    schedule = mcal.get_calendar("NASDAQ").schedule(grid.day.min().date(), grid.day.max().date())
    full = schedule.market_close - schedule.market_open == pd.Timedelta(minutes=CLOSE)
    schedule = schedule[full]
    days = schedule.index.tz_localize("UTC")
    opens = pd.DatetimeIndex(schedule.market_open)
    for symbol in SYMBOLS:
        sessions = grid.loc[grid.symbol.eq(symbol)].sort_values("day")
        if (len(sessions) != len(days) or not sessions.day.eq(days).all()
                or not sessions.market_open.eq(opens).all()):
            raise ValueError(f"{symbol} disagrees with the full-session Nasdaq calendar")
    return grid, days, opens


def _minutes(path, symbol, accepted):
    """Check all minutes against the contract already selected by the audit."""
    if accepted.contract.isna().any() or accepted.contract.eq("").any():
        raise ValueError(f"Missing selected contract for {symbol}")
    df = pd.read_parquet(
        path, columns=["day", "minute", "contract", *OHLCV],
        filters=[("symbol", "==", symbol), ("day", ">=", START), ("day", "<", STOP)],
    ).sort_values(["day", "minute"])
    if (len(df) != CLOSE * len(accepted) or df.isna().any().any()
            or not df.day.eq(accepted.day.repeat(CLOSE).array).all()
            or not df.minute.eq(np.tile(np.arange(CLOSE), len(accepted))).all()
            or not df.contract.eq(accepted.contract.repeat(CLOSE).array).all()):
        raise ValueError(f"Missing, duplicate or wrong-contract minutes for {symbol}")
    values = df[OHLCV].to_numpy(dtype=float)
    o, h, l, c, volume = values.T
    if (not np.isfinite(values).all() or (l <= 0).any() or (volume <= 0).any()
            or (np.minimum(o, c) < l).any() or (np.maximum(o, c) > h).any()):
        raise ValueError(f"Invalid OHLCV for {symbol}")
    return values.reshape(len(accepted), CLOSE, len(OHLCV))


def load_audit(audit_folder: Path) -> Audit:
    """Load once for a multi-horizon study, validating only the discovery window."""
    folder = Path(audit_folder)
    grid, days, opens = _grid(folder)
    path = folder / "minutes.parquet"
    valid = grid.loc[grid.status.eq("ok")].sort_values("day")
    if pq.read_metadata(path).num_rows != CLOSE * len(valid):
        raise ValueError("Minute count disagrees with the audit")
    bars = {}
    for symbol in SYMBOLS:
        accepted = valid.loc[valid.symbol.eq(symbol)]
        bars[symbol] = np.full((len(days), CLOSE, len(OHLCV)), np.nan)
        bars[symbol][days.get_indexer(accepted.day)] = _minutes(path, symbol, accepted)
    return Audit(days, opens, bars)


def _scale(returns):
    """Prior RMS per clock slot. A missing current return does not erase its past."""
    scale = np.full_like(returns, np.nan, dtype=float)
    for slot, x in enumerate(returns.T):
        valid = np.flatnonzero(np.isfinite(x))
        count = np.searchsorted(valid, np.arange(len(x)), side="left")
        days = np.flatnonzero(count >= HISTORY)
        days = days[days - valid[count[days] - HISTORY] <= LIMIT]
        prior = valid[count[days, None] - np.arange(1, HISTORY + 1)]
        scale[days, slot] = np.sqrt(np.mean(x[prior] ** 2, axis=1))
    scale[scale <= 0] = np.nan
    return scale


def _raw(bars, horizon):
    """One completed window [T−20, T−5) per slot, with no cross-session bars."""
    start = FIRST - BUFFER - WINDOW
    stride = slice(start, CLOSE - WINDOW - BUFFER, horizon)
    o = bars[:, stride, 0]
    c = bars[:, FIRST - BUFFER - 1:CLOSE - BUFFER - 1:horizon, 3]
    h = sliding_window_view(bars[:, :, 1], WINDOW, axis=1)[:, stride].max(axis=2)
    l = sliding_window_view(bars[:, :, 2], WINDOW, axis=1)[:, stride].min(axis=2)
    volume = sliding_window_view(bars[:, :, 4], WINDOW, axis=1)[:, stride].sum(axis=2)
    width = np.where(h > l, h - l, np.nan)
    return {"ret": np.log(c / o), "range": np.log(h / l), "volume": volume,
            "upper": (h - np.maximum(o, c)) / width, "lower": (np.minimum(o, c) - l) / width}


def from_audit(audit: Audit, horizon: int) -> pd.DataFrame:
    """Build day-major slots. No row or earlier rank is filtered by another market."""
    if horizon not in HORIZONS or not isinstance(horizon, (int, np.integer)):
        raise ValueError("Expected 5, 15, 30 or 60 minutes")
    if audit.days.empty or audit.days.min() < START or audit.days.max() >= STOP:
        raise ValueError("Dates outside discovery")
    offsets = np.arange(FIRST, CLOSE, horizon)
    slots = np.tile(np.arange(len(offsets)), len(audit.days))
    cutoff = audit.opens.repeat(len(offsets)) + pd.to_timedelta(offsets[slots], unit="min")
    nq = audit.bars["NQ"]
    raw = np.log(nq[:, offsets + horizon - 1, 3] / nq[:, offsets, 0])
    scale = _scale(raw)
    columns = dict(day=audit.days.repeat(len(offsets)), slot=slots, cutoff=cutoff,
                   end=cutoff + pd.Timedelta(minutes=horizon),
                   available_at=cutoff - pd.Timedelta(minutes=BUFFER),
                   y_raw=raw.ravel(), scale=scale.ravel(), y=(raw / scale).ravel())
    for symbol in SYMBOLS:
        values = _raw(audit.bars[symbol], horizon)
        columns[f"{symbol}_raw_ret"] = values["ret"].ravel()
        for name, x in values.items():
            ranks = np.column_stack([past_percentiles(v, HISTORY, LIMIT) for v in x.T])
            columns[f"{symbol}_{name}"] = (ranks.ravel() - .5) * np.sqrt(12)
    return pd.DataFrame(columns)


def build(audit_folder: Path, horizon: int) -> pd.DataFrame:
    return from_audit(load_audit(audit_folder), horizon)
