"""Construct the v2 daily-source to cash-session discovery calendar."""

import hashlib
import json

import numpy as np
import pandas as pd

from build_features import KEY, PLAN, registry, read_toml
from feature_plan import CONFIG, SYNC
from features import calculate, PRICES
from nq_sessions import START, STOP, CONFIRM_END

ENDS = {"futures": pd.Timestamp("2019-01-01", tz="UTC"), "bitcoin": STOP}
BASE = ["constant", "tue", "wed", "thu", "fri", "last", "five", "range", "body", "log_scale"]
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def targets(frame, *, end=STOP):
    """Controls are strictly lagged. Keep each missing scheduled position explicit."""
    df = frame.set_index("day").sort_index()
    if (end not in (STOP, CONFIRM_END) or df.empty or not df.index.is_unique or df.index.max() >= end
            or not df.market_close.sub(df.market_open).eq(pd.Timedelta(minutes=390)).all()
            or not df.market_open.dt.normalize().eq(df.index).all()
            or not df.market_open.dt.tz_convert("America/New_York").dt.strftime("%H:%M").eq("09:30").all()
            or not (df.market_close.shift() + HOUR < df.market_open).iloc[1:].all()):
        raise ValueError("Invalid cash calendar")
    price = df[PRICES].where(df.status.eq("ok"), np.nan)
    r = np.log(price.close / price.open)
    # Carry the last 20 valid *values* only while they are inside the preceding 30 slots.
    history = r.dropna().pow(2).rolling(20).mean().pow(.5)
    scale = history.reindex(r.index).ffill().shift().where(r.shift().rolling(30, min_periods=20).count() >= 20)
    scale = scale.where(scale.gt(0))
    out = df[["market_open", "market_close", "status", "contract", "roll"]].copy()
    out["source_day"] = df.index - pd.offsets.BDay(1)
    out["scale"] = scale
    out["target"] = r / scale
    out["constant"] = 1.
    for i, name in enumerate(BASE[1:5], 1):
        out[name] = (df.index.day_of_week == i).astype(float)
    out["last"] = r.shift() / scale
    out["five"] = r.shift().rolling(5).mean() / scale
    out["range"] = np.log(price.high / price.low).shift() / scale
    spread = price.high - price.low
    out["body"] = ((price.close - price.open) / spread.where(spread.gt(0))).shift()
    out["log_scale"] = np.log(scale)
    out["ready"] = np.isfinite(out[BASE + ["target"]]).all(axis=1)
    return out.reset_index()


def source_data(source, *, end=None, symbol=None):
    if end is None:
        end = ENDS[source]
    if end > STOP and (end != CONFIRM_END or source != "futures" or symbol != "HG.v.0"):
        raise ValueError("Only copper may enter confirmation")
    subset = [] if symbol is None else [("symbol", "==", symbol)]
    start = pd.Timestamp(read_toml(CONFIG / f"{source}.toml")["start"], tz="UTC")
    stop = end - DAY
    grid = pd.read_parquet(
        SYNC / "source_calendar.parquet",
        filters=subset + [("source_file", "==", source), ("source_day", ">=", start), ("source_day", "<", stop)],
        columns=KEY + ["source_day", "day_type", "status", "contract_changed", "available_at"])
    price = pd.read_parquet(
        SYNC.parent / f"{source}.parquet",
        filters=subset + [("ts_event", ">=", start), ("ts_event", "<", stop)],
        columns=KEY + ["ts_event", "instrument_id"] + PRICES).rename(columns={"ts_event": "source_day"})
    joined = grid.merge(price, how="outer", on=KEY + ["source_day"], validate="one_to_one")
    observed = ~joined.status.isin(["missing", "outside_history"])
    if (joined.status.isna().any() or not observed.eq(joined.instrument_id.notna()).all()
            or not joined.available_at.eq(joined.source_day + DAY + HOUR).all()):
        raise ValueError("Daily inputs disagree with the one-hour availability model")
    return joined


def align(values, calendar, end):
    selected = calendar.loc[calendar.ready & calendar.day.lt(end)]
    pairs = values.dropna(subset=["percentile"]).merge(
        selected, on="source_day", how="inner", validate="many_to_one")
    if (not pairs.available_at.lt(pairs.market_open).all()
            or not pairs.available_at.eq(pairs.source_day + DAY + HOUR).all()
            or not pairs.source_day.eq(pairs.day - pd.offsets.BDay(1)).all()
            or not pairs.percentile.between(0, 1).all()
            or pairs.duplicated(["day", "test_id"]).any()):
        raise ValueError("Invalid source alignment")
    return pairs.sort_values(["test_id", "day"])


def build_calendar(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    bars = pd.read_parquet(folder / "sessions.parquet", filters=[("day", "<", STOP)])
    if (meta["end_exclusive"] != str(STOP.date()) or len(bars) != meta["sessions"]
            or bars.day.min() != START or bars.day.max() != STOP - DAY):
        raise ValueError("Unexpected session coverage")
    audit = hashlib.sha256(bars.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    if audit != meta["session_hash"]:
        raise ValueError("Session archive changed")
    plan = read_toml(PLAN)
    tests = registry(SYNC.parent, plan)
    tests = tests.loc[tests.source.isin(ENDS)].copy()
    tests["test_id"] = tests.test_id.str.replace("v1/", "v2/", regex=False)
    if len(tests) != 357 or tests.test_id.duplicated().any():
        raise ValueError("Unexpected v2 registry")
    calendars, samples = [], []
    for source, definitions in tests.groupby("source"):
        end = ENDS[source]
        if not definitions.discovery_end_exclusive.eq(end.date()).all():
            raise ValueError("Unexpected discovery dates")
        calendar = targets(bars[bars.day.lt(end)])
        calendars.append(calendar.assign(source=source))
        markets = source_data(source).groupby(KEY)
        for key, group in definitions.groupby(KEY):
            values = calculate(markets.get_group(key), group, plan)
            samples.append(align(values[["test_id", "source_day", "available_at", "percentile"]],
                                 calendar, end))
    return tests, pd.concat(calendars, ignore_index=True), pd.concat(samples, ignore_index=True)
