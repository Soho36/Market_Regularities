"""Audit raw NQ minute contracts and build discovery-only US cash-hour sessions."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import databento as db
import databento_dbn as dbn
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from feature_plan import SYNC
from staging import staging_directory

STOP = pd.Timestamp("2022-01-01", tz="UTC")
CONFIRM_END = pd.Timestamp("2025-01-01", tz="UTC")
START = pd.Timestamp("2010-06-07", tz="UTC")
MINUTE = 60_000_000_000
ROOT = SYNC.parent.parent / "v2"
PRICES = ["open", "high", "low", "close"]


def bounded_records(records, end):
    """Scan only timestamps up to the boundary, then expose the strictly earlier prefix."""
    if end not in (STOP, CONFIRM_END):
        raise ValueError("Unsupported cutoff")
    raw = memoryview(records).cast("B")
    offset = records.dtype.fields["ts_event"][1]
    timestamp = struct.Struct("<Q").unpack_from
    boundary = end.value
    for i, pos in enumerate(range(offset, len(raw), records.dtype.itemsize)):
        if timestamp(raw, pos)[0] >= boundary:
            return records[:i]
    return records


def read_prefix(path, end=STOP):
    """Use only the specified sorted prefix of the uncompressed DBN v3 file."""
    with path.open("rb") as file:
        header = file.read(8)
    if header[:4] != b"DBN\x03":
        raise ValueError("Expected uncompressed DBN v3")
    store = db.DBNStore.from_file(path)
    with store.reader:
        meta = store.metadata
        if (meta.dataset != "GLBX.MDP3" or str(meta.schema) != "ohlcv-1m" or meta.ts_out
                or store.symbols != ["NQ.FUT"] or store.start > START or store.end < end):
            raise ValueError("Expected the NQ.FUT one-minute archive covering this stage")
        mappings = meta.mappings
    offset = 8 + int.from_bytes(header[4:], "little")
    dtype = np.dtype(dbn.OHLCVMsg._dtypes)
    if dtype.itemsize != 56 or (path.stat().st_size - offset) % dtype.itemsize:
        raise ValueError("Unexpected record size or truncated file")
    records = np.memmap(path, dtype=dtype, mode="r", offset=offset)
    data = bounded_records(records, end)
    ts = data["ts_event"]
    if end == CONFIRM_END and (not len(ts) or ts[-1] < (end - pd.Timedelta(days=1)).value):
        raise ValueError("Minute archive ends before the last scheduled day")
    if (not len(ts) or ts[-1] >= end.value or (ts[1:] < ts[:-1]).any()
            or (ts % MINUTE).any() or (data["length"] != 14).any()
            or (data["rtype"] != int(dbn.RType.OHLCV_1M)).any()):
        raise ValueError("Unsorted, off-grid or invalid minute record")
    return data, mappings


def aggregate(data, schedule, mappings):
    """Group by contract within [open, close). Audit every record before selection."""
    starts = schedule.market_open.dt.as_unit("ns").astype("int64").to_numpy()
    ts = data["ts_event"].astype("int64")
    idx = np.searchsorted(starts, ts, side="right") - 1
    keep = (idx >= 0) & (ts < starts[idx] + 390 * MINUTE)
    sub = data[keep]
    minute = (ts[keep] - starts[idx[keep]]) // MINUTE
    o, h, l, c = (sub[k] for k in PRICES)
    valid = ((l > 0) & (h < 2**63 - 1) & (l <= np.minimum(o, c))
             & (h >= np.maximum(o, c)) & (sub["volume"] > 0))
    df = pd.DataFrame(dict(slot=idx[keep], instrument_id=sub["instrument_id"], minute=minute,
                           valid=valid, volume=sub["volume"],
                           **{k: sub[k] / dbn.FIXED_PRICE_SCALE for k in PRICES}))
    if df.duplicated(["slot", "instrument_id", "minute"]).any():
        raise ValueError("Duplicate contract-minute")
    bars = df.groupby(["slot", "instrument_id"], as_index=False).agg(
        minutes=("minute", "size"), valid=("valid", "all"), volume=("volume", "sum"),
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
    )
    bars["day"] = schedule.index.take(bars.slot)
    # Map by date too. Instrument IDs and single-digit expiration years can repeat.
    lookup = {}
    for symbol, intervals in mappings.items():
        for period in intervals:
            lookup.setdefault(int(period["symbol"]), []).append(
                (period["start_date"], period["end_date"], symbol))
    names = []
    for row in bars.itertuples():
        day = row.day.date()
        name, = [name for a, b, name in lookup[row.instrument_id] if a <= day < b]
        names.append(name)
    bars["contract"] = names
    return bars.loc[bars.contract.str.fullmatch(r"NQ[HMUZ]\d")].copy()


def choose(bars, schedule):
    """Lag the volume leader before joining current prices. Never substitute today's winner."""
    complete = bars.loc[bars.valid & bars.minutes.eq(390)]
    leaders = complete.sort_values(["day", "volume", "contract"], ascending=[True, False, True])
    leaders = leaders.drop_duplicates("day").set_index("day").contract
    eligible = schedule.condition.eq("available")
    result = schedule.copy()
    result["selection_day"] = result.index.to_series().shift()
    result["contract"] = leaders.reindex(schedule.index).where(eligible).shift()
    result = result.reset_index().merge(bars.drop(columns="slot"), on=["day", "contract"],
                                         how="left", validate="one_to_one")
    result["status"] = np.select(
        [result.condition.ne("available"), result.contract.isna(), result.minutes.isna(),
         result.minutes.ne(390), ~result.valid.eq(True)],
        ["quality", "no_previous_leader", "missing", "incomplete", "invalid"], default="ok")
    result["roll"] = (result.contract.ne(result.contract.shift())
                      & result.contract.notna() & result.contract.shift().notna())
    result.loc[result.status.ne("ok"), PRICES] = np.nan
    return result


def build_sessions(path, end):
    data, mappings = read_prefix(path, end)
    schedule = mcal.get_calendar("NASDAQ").schedule(START.date(), (end - pd.Timedelta(days=1)).date())
    schedule = schedule[schedule.market_close - schedule.market_open == pd.Timedelta(minutes=390)].copy()
    schedule.index = schedule.index.tz_localize("UTC").rename("day")
    flags = json.loads(path.with_name("condition.json").read_text(encoding="utf-8"))
    conditions = {r["date"]: r["condition"] for r in flags}
    schedule["condition"] = schedule.index.strftime("%Y-%m-%d").map(conditions).fillna("unknown")
    bars = aggregate(data, schedule, mappings)
    result = choose(bars, schedule)
    # Compare to v1 only after selection. These IDs never enter the choice.
    daily = pd.read_parquet(SYNC.parent / "futures.parquet", columns=["ts_event", "instrument_id"],
                            filters=[("symbol", "==", "NQ.v.0"), ("ts_event", "<", end)])
    result["daily_id"] = result.day.map(daily.set_index("ts_event").instrument_id)
    ok = result[result.status.eq("ok")]
    if ok.empty or result.day.ge(end).any() or not ok.selection_day.lt(ok.day).all():
        raise ValueError("Invalid sessions")
    digest = hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode())
    digest.update(data)
    content = result.to_csv(index=False, lineterminator="\n").encode()
    digest.update(content)
    manifest = dict(digest=digest.hexdigest(), session_hash=hashlib.sha256(content).hexdigest(),
                    end_exclusive=str(end.date()), records=len(data),
                    sessions=len(result), status=result.status.value_counts().to_dict(),
                    switches=int(result.roll.sum()), both_ids=int(ok.daily_id.notna().sum()),
                    same_daily_id=int(ok.instrument_id.eq(ok.daily_id).sum()))
    return result, manifest


def audit(path):
    result, manifest = build_sessions(path, STOP)
    dest = ROOT / ("sessions-" + manifest["digest"][:12])
    ROOT.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        with staging_directory(ROOT) as stage:
            result.to_parquet(stage / "sessions.parquet", index=False)
            result.drop(columns=PRICES).to_csv(stage / "audit.csv", index=False)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stage.rename(dest)
    print(json.dumps(manifest, indent=2), dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    audit(parser.parse_args().archive)
