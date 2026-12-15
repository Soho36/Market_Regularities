"""Build the NQ UTC calendar and exact-date, feed-specific alignment tables offline."""

import argparse
from datetime import date

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from audit_daily import CONFIGS, OUT
from download import ROOT, read_request

DEST = OUT / "sync"
DAY = pd.Timedelta(days=1)
LAGS = (1, 2, 3)
KEY = ["dataset", "symbol"]
TARGET = "NQ.v.0"
SUMMARY = "EQUS.SUMMARY"
OHLCV = ["open", "high", "low", "close", "volume"]
CALENDARS = {
    "CME Globex Equity": "NQ ES YM",
    "CME Globex Fixed Income": "ZT ZN ZB",
    "CMEGlobex_FX": "6A 6J 6E 6C",
    "CMEGlobex_EnergyAndMetals": "NG CL GC HG SI",
    "CMEGlobex_Grains": "ZC ZW ZS",
    "CMEGlobex_Livestock": "HE LE",
    "CME Globex Crypto": "BTC",
}
BY_ROOT = {root: name for name, roots in CALENDARS.items() for root in roots.split()}


def calendar_name(dataset, symbol):
    if dataset in ("XNAS.ITCH", SUMMARY):
        return "NASDAQ"
    if dataset == "GLBX.MDP3" and symbol.split(".")[0] in BY_ROOT:
        return BY_ROOT[symbol.split(".")[0]]
    raise ValueError(f"No calendar configured for {dataset} / {symbol}")


def day_types(days, name):
    """Same-date session flags only. Never change a UTC bar's boundaries."""
    cal = mcal.get_calendar(name)
    schedule = cal.schedule(days[0].date(), days[-1].date())
    labels = days.tz_localize(None)
    special = cal.early_closes(schedule).index.union(cal.late_opens(schedule).index)
    return np.select(
        [labels.day_of_week >= 5, ~labels.isin(schedule.index), labels.isin(special)],
        ["weekend", "closed", "shortened"], default="regular",
    )


def available_at(days, dataset, buffer):
    """Modeled earliest use. The files have no per-record arrival times."""
    if pd.isna(buffer) or buffer < pd.Timedelta(0):
        raise ValueError("Buffer must be nonnegative")
    if dataset == SUMMARY:
        local = days.tz_localize(None) + pd.Timedelta(hours=20, minutes=15)
        return local.tz_localize("America/New_York").tz_convert("UTC") + buffer
    return days + DAY + buffer


def load_metadata():
    frames = []
    for name in CONFIGS:
        req = read_request(ROOT / "config" / f"{name}.toml")
        cols = KEY + ["ts_event", "bar_valid", "condition"]
        if req.get("stype_in") == "continuous":
            cols.append("contract_changed")
        part = pd.read_parquet(OUT / f"{name}.parquet", columns=cols)
        if (req["schema"] != "ohlcv-1d" or set(part.symbol) != set(req["symbols"])
                or set(part.dataset) != {req["dataset"]}):
            raise ValueError(f"Audit output disagrees with {name}.toml")
        if "contract_changed" not in part:
            part["contract_changed"] = False
        part["source_file"] = name
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def build_calendar(bars, buffer=pd.Timedelta(hours=1)):
    """Keep missing dates explicit for each (feed, symbol), including weekends."""
    times = bars.ts_event
    if str(times.dt.tz) != "UTC" or not times.eq(times.dt.normalize()).all():
        raise ValueError("Expected UTC midnight timestamps")
    if bars.duplicated(KEY + ["ts_event"]).any() or bars[KEY].isna().any().any():
        raise ValueError("Duplicate or incomplete source keys")
    nq = bars.loc[(bars.dataset == "GLBX.MDP3") & (bars.symbol == TARGET), "ts_event"]
    if nq.empty:
        raise ValueError("Missing NQ reference series")
    days = pd.date_range(nq.min() - max(LAGS) * DAY, nq.max(), freq="D")
    schedules, releases, frames = {}, {}, []
    for (dataset, symbol), group in bars.groupby(KEY):
        name = calendar_name(dataset, symbol)
        if name not in schedules:
            schedules[name] = day_types(days, name)
        if dataset not in releases:
            releases[dataset] = available_at(days, dataset, buffer)
        frame = group.set_index("ts_event").reindex(days)
        frame["dataset"] = dataset
        frame["symbol"] = symbol
        frame["source_file"] = group.source_file.iloc[0]
        frame["calendar"] = name
        frame["day_type"] = schedules[name]
        frame["available_at"] = releases[dataset]
        frame["status"] = np.select(
            [~days.to_series().between(group.ts_event.min(), group.ts_event.max()),
             ~days.isin(group.ts_event),
             ~frame.bar_valid.eq(True),
             ~frame.condition.eq("available").fillna(False),
             frame.contract_changed.eq(True)],
            ["outside_history", "missing", "invalid", "quality", "switch"],
            default="ok",
        )
        frames.append(frame.rename_axis("source_day").reset_index())
    grid = pd.concat(frames, ignore_index=True)
    target = grid.loc[
        grid.dataset.eq("GLBX.MDP3") & grid.symbol.eq(TARGET) & grid.source_day.ge(nq.min()),
        ["source_day", "day_type", "status", "condition", "contract_changed"],
    ].rename(columns={"source_day": "cutoff", "day_type": "target_type", "status": "target_status"})
    target["primary_target"] = target.target_type.eq("regular") & target.target_status.eq("ok")
    return grid, target.reset_index(drop=True)


def align(grid, target, lag):
    """Match exact UTC dates. Outcome-side flags are only for retrospective sampling."""
    if lag not in LAGS:
        raise ValueError(f"Expected lag in {LAGS}")
    pairs = grid[KEY + ["source_file", "source_day", "day_type", "available_at", "status"]].copy()
    pairs["lag_days"] = lag
    pairs["cutoff"] = pairs.source_day + lag * DAY
    pairs = pairs.merge(target[["cutoff", "target_type", "target_status"]],
                        on="cutoff", validate="many_to_one")
    # Block the entire pending slot, even if a later archive reveals it was empty.
    pairs["source_status"] = pairs.pop("status").where(
        pairs.available_at.lt(pairs.cutoff), "pending"
    )
    pairs["cohort"] = np.select(
        [pairs.target_type.eq("weekend"), pairs.day_type.eq("weekend"),
         pairs.target_type.ne("regular") | pairs.day_type.ne("regular")],
        ["weekend_target", "weekend_source", "special_session"], default="weekday",
    )
    pairs["eligible_pair"] = pairs.source_status.eq("ok") & pairs.target_status.eq("ok")
    pairs["primary_pair"] = pairs.eligible_pair & pairs.cohort.eq("weekday")
    return pairs


def snapshot(day: date, lag=2, folder=DEST):
    """Source-only status at an NQ cutoff. No target quality, outcome or future price."""
    if lag not in LAGS:
        raise ValueError(f"Expected lag in {LAGS}")
    cutoff = pd.Timestamp(day, tz="UTC")
    cols = KEY + ["source_file", "source_day", "available_at", "day_type", "source_status"]
    rows = pd.read_parquet(folder / f"lag{lag}.parquet", columns=cols,
                           filters=[("cutoff", "==", cutoff)])
    if rows.empty:
        raise ValueError("Cutoff outside NQ calendar")
    return rows.sort_values(KEY).reset_index(drop=True)


def latest(day: date, folder=DEST):
    """Report the age of the last completed observation, never fill an exact lag."""
    cutoff = pd.Timestamp(day, tz="UTC")
    keys = snapshot(day, 2, folder)[KEY]
    cols = KEY + ["source_day", "available_at", "day_type", "status"]
    past = pd.read_parquet(folder / "source_calendar.parquet", columns=cols,
                           filters=[("available_at", "<", cutoff)])
    observed = past[~past.status.isin(["missing", "outside_history"])]
    last = observed.sort_values("source_day").drop_duplicates(KEY, keep="last")
    result = keys.merge(last, how="left", on=KEY, validate="one_to_one")
    result["status"] = result.status.fillna("no_history")
    result["age_days"] = (cutoff - result.source_day).dt.days.astype("Int64")
    return result


def predictors(day: date, lag=2, *, source_type="regular", folder=DEST):
    """Read only usable OHLCV for the exact requested source day and day type."""
    rows = snapshot(day, lag, folder)
    rows = rows[rows.source_status.eq("ok") & rows.day_type.eq(source_type)]
    if not rows.available_at.lt(pd.Timestamp(day, tz="UTC")).all():
        raise ValueError("Observation violates cutoff")
    result = []
    for name, group in rows.groupby("source_file"):
        if name not in CONFIGS:
            raise ValueError("Unknown input")
        prices = pd.read_parquet(
            folder.parent / f"{name}.parquet", columns=KEY + OHLCV,
            filters=[("ts_event", "==", group.source_day.iloc[0]),
                     ("symbol", "in", group.symbol.tolist())],
        )
        joined = group.merge(prices, on=KEY, validate="one_to_one")
        if len(joined) != len(group):
            raise ValueError("Rebuild alignment after changing audit files")
        result.append(joined)
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame(columns=list(rows) + OHLCV)


def build(buffer_hours=1):
    grid, target = build_calendar(load_metadata(), pd.Timedelta(hours=buffer_hours))
    DEST.mkdir(parents=True, exist_ok=True)
    target.to_csv(DEST / "nq_calendar.csv", index=False)
    grid.to_parquet(DEST / "source_calendar.parquet", index=False)
    counts = []
    for lag in LAGS:
        pairs = align(grid, target, lag)
        pairs.to_parquet(DEST / f"lag{lag}.parquet", index=False)
        counts.append(pairs.groupby(KEY + ["lag_days", "cohort"], as_index=False).agg(
            dates=("cutoff", "size"), eligible=("eligible_pair", "sum"),
            primary=("primary_pair", "sum"),
        ))
    pd.concat(counts, ignore_index=True).to_csv(DEST / "coverage.csv", index=False)
    print(f"{len(target):,} UTC dates, {target.primary_target.sum():,} primary NQ dates")
    print(f"Modeled buffer: {buffer_hours} hours. Output: {DEST}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("build")
    generate.add_argument("--buffer-hours", type=int, default=1)
    query = commands.add_parser("show")
    query.add_argument("day", type=date.fromisoformat)
    mode = query.add_mutually_exclusive_group()
    mode.add_argument("--lag", type=int, choices=LAGS, default=2)
    mode.add_argument("--latest", action="store_true", help="Inspect most recent bar and age")
    args = parser.parse_args()
    if args.action == "build":
        build(args.buffer_hours)
    else:
        print(f"NQ cutoff {args.day} 00:00 UTC. Availability is modeled.")
        view = latest(args.day) if args.latest else snapshot(args.day, args.lag)
        print(view.to_string(index=False))


if __name__ == "__main__":
    main()
