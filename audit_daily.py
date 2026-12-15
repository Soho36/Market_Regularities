"""Verify daily DBN conversions and build local, source-specific research tables."""

import argparse
import json
from datetime import date, timedelta

import databento as db
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from download import ROOT, historical_client, output_folder, read_request
from coverage_map import render_map

CONFIGS = ("futures", "bitcoin", "etfs", "etfs_summary")
OUT = ROOT / "data" / "daily"
CONDITIONS = ROOT / "data" / "conditions"
PRICES = ["open", "high", "low", "close"]


def refresh_conditions(requests):
    """Fetch dataset-wide quality flags only, without requesting price data."""
    client = historical_client()
    CONDITIONS.mkdir(parents=True, exist_ok=True)
    for dataset in sorted({req["dataset"] for req in requests}):
        group = [r for r in requests if r["dataset"] == dataset]
        start = min(r["start"] for r in group)
        last = date.fromisoformat(max(r["end"] for r in group)) - timedelta(days=1)
        flags = client.metadata.get_dataset_condition(dataset, start, last)
        (CONDITIONS / f"{dataset}.json").write_text(json.dumps(flags), encoding="utf-8")


def verify_files(req):
    folder = output_folder(req)
    df = pq.read_table(folder / "bars.parquet").to_pandas(ignore_metadata=True)
    store = db.DBNStore.from_file(folder / "bars.dbn.zst")
    with store.reader:
        source = store.to_df().reset_index()
    for col in df.columns:
        if col in PRICES:
            np.testing.assert_allclose(df[col], source[col], rtol=0, atol=1e-9)
        else:
            np.testing.assert_array_equal(df[col].to_numpy(), source[col].to_numpy())
    if set(df.symbol) != set(req["symbols"]):
        raise ValueError(f"Unexpected symbol coverage in {folder}")
    dates = df.ts_event
    if dates.min() < pd.Timestamp(req["start"], tz="UTC") or dates.max() >= pd.Timestamp(req["end"], tz="UTC"):
        raise ValueError(f"Timestamp out of range in {folder}")
    return df


def annotate(frame, conditions, futures):
    """Keep original OHLCV, making contract switches and quality warnings explicit."""
    df = frame.sort_values(["symbol", "ts_event"]).reset_index(drop=True)
    if df.duplicated(["symbol", "ts_event"]).any():
        raise ValueError("Duplicate symbol/timestamp in daily data")
    if df[["symbol", "ts_event", "instrument_id"]].isna().any().any():
        raise ValueError("Missing daily key")
    flags = df.ts_event.dt.strftime("%Y-%m-%d").map(conditions)
    df["condition"] = flags.astype("string").fillna("unknown")
    # Negative energy prices can be genuine. Keep them but avoid percentage returns.
    df["bar_valid"] = (
        np.isfinite(df[PRICES + ["volume"]]).all(axis=1)
        & df.low.le(df[["open", "close"]].min(axis=1))
        & df.high.ge(df[["open", "close"]].max(axis=1))
        & df.volume.gt(0)
    )
    if futures:
        group = df.groupby("symbol")
        prev_id = group.instrument_id.shift()
        df["contract_changed"] = prev_id.notna() & df.instrument_id.ne(prev_id)
        prev_close = group.close.shift()
        usable = df.bar_valid & df.condition.eq("available") & df.close.gt(0)
        valid_pair = usable & usable.groupby(df.symbol).shift(fill_value=False)
        df["return_from_prev_bar"] = (
            df.close / prev_close.where(valid_pair & ~df.contract_changed) - 1
        )
    return df


def audit(name, req):
    df = verify_files(req)
    dataset = req["dataset"]
    flags = json.loads((CONDITIONS / f"{dataset}.json").read_text(encoding="utf-8"))
    conditions = {r["date"]: r["condition"] for r in flags}
    futures = req.get("stype_in") == "continuous"
    bars = annotate(df, conditions, futures)
    bars["dataset"] = dataset
    bars.to_parquet(OUT / f"{name}.parquet", index=False)
    rows = []
    for symbol, g in bars.groupby("symbol"):
        rows.append(dict(
            dataset=dataset, symbol=symbol, bars=len(g),
            first=g.ts_event.min().date(), last=g.ts_event.max().date(),
            switches=int(g.contract_changed.sum()) if futures else None,
            degraded=int(g.condition.eq("degraded").sum()),
            unknown=int(g.condition.eq("unknown").sum()),
            invalid=int((~g.bar_valid).sum()),
            weekend=int(g.ts_event.dt.day_of_week.ge(5).sum()),
        ))
    print(f"{name}: verified {len(bars):,} bars across {len(rows)} symbols")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-conditions", action="store_true", help="Request quality metadata")
    args = parser.parse_args()
    requests = {name: read_request(ROOT / "config" / f"{name}.toml") for name in CONFIGS}
    if args.refresh_conditions:
        refresh_conditions(list(requests.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([row for name, req in requests.items() for row in audit(name, req)])
    summary["switches"] = summary.switches.astype("Int64")
    summary.to_csv(OUT / "coverage.csv", index=False)
    render_map(summary, OUT / "coverage.html")
    print(summary.groupby("dataset")[["bars", "switches", "degraded", "unknown", "invalid", "weekend"]].sum())


if __name__ == "__main__":
    main()
