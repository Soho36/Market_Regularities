"""Build the synchronized, pre-2019 V3 minute archive from local NQ, ES, YM and RTY files."""

import argparse
import hashlib
import io
import json
import struct
from pathlib import Path

import databento as db
import databento_dbn as dbn
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from nq_sessions import START, MINUTE, PRICES, choose
from staging import staging_directory

STOP = pd.Timestamp("2019-01-01", tz="UTC")
DATA = Path(__file__).resolve().parent / "data"
ROOT = DATA / "v3"
# V2 sessions-8d7bf34b8232, only accepted day, contract and OHLCV through 2018.
NQ_REFERENCE = "90d2f94da8dfacca2553c98e4f98036a173381ebbab9832bc0bc0c199c3784ff"
SOURCES = {
    "NQ": "MNQ_16_YEARS/NQ_*/glbx-mdp3-*.ohlcv-1m.dbn",
    "ES": "ES_16_YEARS/ES_full.ohlcv-1m.csv",
    "YM": "YM_16_YEARS/source/glbx-mdp3-*.ohlcv-1m.dbn",
    "RTY": "RTY_16_YEARS/source/glbx-mdp3-*.ohlcv-1m.dbn",
}
COLUMNS = ["symbol", "day", "minute", *PRICES, "volume", "contract"]


def dbn_prefix(records):
    """Stop at the first timestamp outside discovery. Read no prices beyond the cutoff."""
    raw = memoryview(records).cast("B")
    timestamp = struct.Struct("<Q").unpack_from
    offset = records.dtype.fields["ts_event"][1]
    boundary = STOP.value
    for i, pos in enumerate(range(offset, len(raw), records.dtype.itemsize)):
        if timestamp(raw, pos)[0] >= boundary:
            return records[:i]
    raise ValueError("Missing discovery boundary in the sorted multi-year DBN")


def csv_prefix(stream):
    """Only parse rows preceding the boundary in the sorted ISO UTC archive."""
    data = io.BytesIO()
    data.write(next(stream))
    cutoff = STOP.date().isoformat().encode()
    for line in stream:
        if line[:10] >= cutoff:
            data.seek(0)
            return data
        data.write(line)
    raise ValueError("Missing discovery boundary in the sorted multi-year CSV")


def session_slots(ts, schedule):
    if (len(ts) == 0 or ts[-1] >= STOP.value or (ts[1:] < ts[:-1]).any() or (ts % MINUTE).any()):
        raise ValueError("Unsorted, off-grid or invalid discovery timestamps")
    starts = schedule.market_open.dt.as_unit("ns").astype("int64").to_numpy()
    idx = np.searchsorted(starts, ts, side="right") - 1
    minute = (ts - starts[idx]) // MINUTE
    keep = (idx >= 0) & (minute >= 0) & (minute < 390)
    return keep, idx[keep], minute[keep].astype("int16")


def read_dbn(path, symbol, schedule):
    with path.open("rb") as stream:
        header = stream.read(8)
    if header[:4] != b"DBN\x03":
        raise ValueError("Expected uncompressed DBN v3")
    store = db.DBNStore.from_file(path)
    with store.reader:
        meta = store.metadata
        if (meta.dataset != "GLBX.MDP3" or str(meta.schema) != "ohlcv-1m" or meta.ts_out
                or str(meta.stype_out) != "instrument_id" or store.symbols != [symbol + ".FUT"]
                or store.start > START or store.end <= STOP):
            raise ValueError(f"Unexpected {symbol} archive metadata")
        lookup = {}
        for name, intervals in meta.mappings.items():
            for interval in intervals:
                lookup.setdefault(int(interval["symbol"]), []).append(
                    (interval["start_date"], interval["end_date"], name))
    offset = 8 + int.from_bytes(header[4:], "little")
    dtype = np.dtype(dbn.OHLCVMsg._dtypes)
    if dtype.itemsize != 56 or (path.stat().st_size - offset) % dtype.itemsize:
        raise ValueError("Unexpected record size or truncated DBN")
    data = dbn_prefix(np.memmap(path, dtype=dtype, mode="r", offset=offset))
    if (data["length"] != 14).any() or (data["rtype"] != int(dbn.RType.OHLCV_1M)).any():
        raise ValueError("Invalid minute record")
    keep, slot, minute = session_slots(data["ts_event"].astype("int64"), schedule)
    sub = data[keep]
    frame = pd.DataFrame(dict(slot=slot, minute=minute, instrument_id=sub["instrument_id"],
                              volume=sub["volume"], **{k: sub[k] / dbn.FIXED_PRICE_SCALE for k in PRICES}))
    # IDs repeat across years. Use the date in addition to the ID, including for spreads.
    names = frame[["slot", "instrument_id"]].drop_duplicates()
    contracts = []
    for row in names.itertuples():
        day = schedule.index[row.slot].date()
        name, = [name for a, b, name in lookup[row.instrument_id] if a <= day < b]
        contracts.append(name)
    names["contract"] = contracts
    frame = frame.merge(names, on=["slot", "instrument_id"], validate="many_to_one")
    return frame, len(data), hashlib.sha256(data).hexdigest()


def read_es(path, schedule):
    with path.open("rb") as stream:
        buf = csv_prefix(stream)
    digest = hashlib.sha256(buf.getbuffer()).hexdigest()
    df = pd.read_csv(buf, dtype={"symbol":"category"})
    if not df.rtype.eq(33).all() or not df.publisher_id.eq(1).all():
        raise ValueError("Expected GLBX.MDP3 one-minute ES records")
    stamp = df.pop("ts_event")
    if not stamp.str.endswith("Z").all():
        raise ValueError("Expected UTC minute timestamps")
    ts = pd.to_datetime(stamp, utc=True, format="ISO8601").dt.as_unit("ns").astype("int64").to_numpy()
    keep, slot, minute = session_slots(ts, schedule)
    frame = df.loc[keep, ["instrument_id", *PRICES, "volume", "symbol"]].copy()
    frame["slot"] = slot
    frame["minute"] = minute
    frame["contract"] = frame.pop("symbol").astype(str)
    return frame, len(df), digest


def select(frame, schedule, symbol):
    """Apply the V2 prior-full-session rule, then retain only the selected minutes."""
    frame = frame[frame.contract.str.fullmatch(symbol + r"[HMUZ]\d").fillna(False)].copy()
    keys = ["slot", "contract"]
    if frame.empty or frame.duplicated(keys + ["minute"]).any() or not frame.minute.between(0, 389).all():
        raise ValueError("Missing, duplicate or off-grid outright minutes")
    ids = frame[keys + ["instrument_id"]].drop_duplicates()
    if ids.duplicated(keys).any() or ids.duplicated(["slot", "instrument_id"]).any():
        raise ValueError("Ambiguous symbol mapping")
    o, h, l, c = (frame[k] for k in PRICES)
    frame["valid"] = (np.isfinite(frame[PRICES + ["volume"]]).all(axis=1)
                      & l.gt(0) & h.lt((2**63 - 1) / dbn.FIXED_PRICE_SCALE)
                      & l.le(np.minimum(o, c)) & h.ge(np.maximum(o, c)) & frame.volume.gt(0))
    bars = frame.groupby(keys, as_index=False).agg(
        minutes=("minute", "size"), valid=("valid", "all"), volume=("volume", "sum"),
        instrument_id=("instrument_id", "first"), open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"))
    bars["day"] = schedule.index.take(bars.slot)
    audit = choose(bars, schedule)
    audit.loc[audit.day.lt(bars.day.min()), "status"] = "before_history"
    audit["symbol"] = symbol
    ok = audit.status.eq("ok")
    if not ok.any() or not audit.loc[ok, "selection_day"].lt(audit.loc[ok, "day"]).all():
        raise ValueError("Invalid contract selection")
    frame["day"] = schedule.index.take(frame.slot)
    chosen = frame.merge(audit.loc[ok, ["day", "contract"]], on=["day", "contract"], validate="many_to_one")
    chosen["symbol"] = symbol
    if len(chosen) != ok.sum() * 390 or not chosen.valid.all():
        raise ValueError("Selected minutes disagree with audit")
    return audit, chosen[COLUMNS].sort_values(["day", "minute"]).reset_index(drop=True)


def audit_market(path, symbol, schedule):
    condition = DATA / "conditions/GLBX.MDP3.json" if symbol == "ES" else path.with_name("condition.json")
    flags = json.loads(condition.read_text(encoding="utf-8"))
    quality = {r["date"]: r["condition"] for r in flags if r["date"] < STOP.date().isoformat()}
    schedule = schedule.copy()
    schedule["condition"] = schedule.index.strftime("%Y-%m-%d").map(quality).fillna("unknown")
    if symbol == "ES":
        raw, count, digest = read_es(path, schedule)
    else:
        raw, count, digest = read_dbn(path, symbol, schedule)
    audit, chosen = select(raw, schedule, symbol)
    ok = audit[audit.status.eq("ok")]
    if symbol == "NQ":
        reference = ok[["day", "contract", *PRICES, "volume"]].to_csv(
            index=False, lineterminator="\n", float_format="%.8f").encode()
        if hashlib.sha256(reference).hexdigest() != NQ_REFERENCE:
            raise ValueError("NQ days, selected contracts or OHLCV differ from the V2 discovery prefix")
    info = dict(prefix_records=count, prefix_sha256=digest, condition_source=condition.name,
                first=str(ok.day.min().date()), last=str(ok.day.max().date()),
                status=audit.status.value_counts().to_dict(), rolls=int(audit.roll.sum()), rows=len(chosen))
    print(symbol, info, flush=True)
    return audit.drop(columns=PRICES), chosen, info


def build(archives):
    schedule = mcal.get_calendar("NASDAQ").schedule(START.date(), (STOP - pd.Timedelta(days=1)).date())
    schedule = schedule[schedule.market_close - schedule.market_open == pd.Timedelta(minutes=390)].copy()
    schedule.index = schedule.index.tz_localize("UTC").rename("day")
    audits, minutes, sources = [], [], {}
    for symbol, pattern in SOURCES.items():
        path, = archives.glob(pattern)
        log, rows, sources[symbol] = audit_market(path, symbol, schedule)
        audits.append(log)
        minutes.append(rows)
    audit = pd.concat(audits, ignore_index=True).to_csv(index=False, lineterminator="\n").encode()
    data = pd.concat(minutes, ignore_index=True)
    meta = dict(stage="audit", start=str(START.date()), end_exclusive=str(STOP.date()), sources=sources,
                sessions_per_symbol=len(schedule), rows=len(data), nq_reference=NQ_REFERENCE,
                audit_sha256=hashlib.sha256(audit).hexdigest())
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for name in ("v3_audit.py", "nq_sessions.py"):
        digest.update(Path(__file__).with_name(name).read_text(encoding="utf-8").encode())
    digest.update(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes())
    meta["digest"] = digest.hexdigest()
    output = ROOT / ("audit-" + meta["digest"][:12])
    ROOT.mkdir(exist_ok=True, parents=True)
    if not output.exists():
        with staging_directory(ROOT) as stage:
            data.to_parquet(stage / "minutes.parquet", index=False, compression="zstd")
            (stage / "audit.csv").write_bytes(audit)
            meta["minutes_sha256"] = hashlib.sha256((stage / "minutes.parquet").read_bytes()).hexdigest()
            (stage / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            stage.rename(output)
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Local archive root containing the four instrument folders")
    build(parser.parse_args().archives)
