"""Shared v3 design and archive checks. No fitting or horizon selection."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from v3_features import START, STOP, SYMBOLS, HORIZONS

HERE = Path(__file__).resolve().parent
ROOT = HERE / "data/v3"
RANKS = ("ret", "range", "volume", "upper", "lower")
CONTROLS = ["NQ_" + name for name in RANKS]
MENU = [(symbol, name) for symbol in SYMBOLS[1:] for name in (*RANKS, "disagreement")]


def fingerprint(path):
    if path.suffix in {".md", ".py", ".txt"}:
        return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def identity(folder, names):
    return {name: fingerprint(folder / name) for name in names}


def validate(frame, h):
    """Reject partial calendars, shifted cutoffs and observations outside discovery."""
    if h not in HORIZONS or frame.empty:
        raise ValueError("Invalid discovery horizon")
    nslots = 360 // h
    local = frame.cutoff.dt.tz_convert("America/New_York")
    if (frame.day.min() != START or frame.day.max() != STOP - pd.Timedelta(days=1)
            or not frame.day.is_monotonic_increasing or not frame.day.dt.day_of_week.lt(5).all()
            or not frame.day.eq(frame.cutoff.dt.normalize()).all()
            or not frame.groupby("day").size().eq(nslots).all()
            or not np.array_equal(frame.slot, np.arange(len(frame)) % nslots)
            or not (local.dt.hour * 60 + local.dt.minute).eq(600 + h * frame.slot).all()
            or not frame.cutoff.eq(frame.cutoff.dt.floor("min")).all()
            or not frame.end.eq(frame.cutoff + pd.Timedelta(minutes=h)).all()
            or not frame.available_at.eq(frame.cutoff - pd.Timedelta(minutes=5)).all()
            or not frame.end.lt(STOP).all()):
        raise ValueError("Calendar timing or discovery boundary violation")


def baseline(frame, slots):
    """Include the intercept with all slot dummies. Drop Monday from weekday effects."""
    return np.column_stack((np.eye(slots)[frame.slot],
                            np.eye(5)[frame.day.dt.day_of_week][:, 1:],
                            frame[CONTROLS], np.log(frame.scale)))


def weeks(days):
    monday = days - pd.to_timedelta(days.dt.day_of_week, unit="D")
    return (monday - monday.min()).dt.days.to_numpy() // 7


def usable(frame, predictor):
    return (np.isfinite(frame[CONTROLS + ["scale", "y"]]).all(axis=1)
            & frame.scale.gt(0) & np.isfinite(predictor))
