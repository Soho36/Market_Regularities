"""Plan, price or download a single multi-symbol Databento OHLCV request."""

import argparse
import hashlib
import json
import os
import re
import sys
import tomllib
import warnings
from collections import Counter
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

import databento as db
import pyarrow.parquet as pq
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent


def read_request(path: Path) -> dict:
    with path.open("rb") as file:
        request = tomllib.load(file)
    if request.keys() - {"stype_in"} != {"dataset", "schema", "symbols", "start", "end"}:
        raise ValueError("Expected dataset, schema, symbols, start, end and optional stype_in.")
    stype = request.get("stype_in", "raw_symbol")
    if stype == "raw_symbol":
        request.pop("stype_in", None)  # Keep the original raw-symbol cache keys.
    elif stype != "continuous":
        raise ValueError("Choose raw_symbol or continuous for stype_in.")
    dataset = request["dataset"]
    if not isinstance(dataset, str) or not re.fullmatch(r"[A-Z0-9]+\.[A-Z0-9]+", dataset):
        raise ValueError("Expected a Databento dataset code such as XNAS.ITCH.")
    if request["schema"] not in ("ohlcv-1d", "ohlcv-1h"):
        raise ValueError("Choose ohlcv-1d or ohlcv-1h.")
    for field in ("start", "end"):
        if type(request[field]) is not date:
            raise ValueError(f"Use an unquoted YYYY-MM-DD date for {field}.")
        request[field] = request[field].isoformat()
    if request["start"] >= request["end"]:
        raise ValueError("The exclusive end must be after start.")

    symbols = request["symbols"]
    if not isinstance(symbols, list) or not 1 <= len(symbols) <= 2000:
        raise ValueError("Supply a list of 1 to 2,000 symbols.")
    for symbol in symbols:
        if (not isinstance(symbol, str) or not symbol.strip() or symbol != symbol.strip()
                or "," in symbol or symbol.upper() == "ALL_SYMBOLS"):
            raise ValueError("Use explicit symbols, one per list entry.")
        if stype == "continuous" and not re.fullmatch(r"[A-Z0-9]+\.[cnv]\.\d+", symbol):
            raise ValueError("Expected a continuous contract such as NQ.v.0.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Duplicate symbols in config.")
    request["symbols"] = sorted(symbols)
    return request


def output_folder(request: dict) -> Path:
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    period = f"{request['start']}_{request['end']}_{digest}"
    return ROOT / "data" / "databento" / request["dataset"] / request["schema"] / period


def historical_client() -> db.Historical:
    key = os.getenv("DATABENTO_API_KEY") or dotenv_values(ROOT / ".env").get("DATABENTO_API_KEY")
    if not key:
        raise ValueError("Set DATABENTO_API_KEY in the environment or project .env first.")
    return db.Historical(key=key)


def usd(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise ValueError("Invalid USD amount.") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a finite, nonnegative USD amount.")
    return amount


def convert(raw: Path, destination: Path, symbols: list[str]) -> dict:
    store = db.DBNStore.from_file(raw)
    with store.reader, warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*truncated.*")
        store.to_parquet(destination)
    counts = Counter()
    with pq.ParquetFile(destination) as bars:
        for batch in bars.iter_batches(columns=["symbol"]):
            counts.update(batch.column(0).to_pylist())
    if not counts or None in counts or "" in counts:
        raise ValueError("Empty result or unmapped symbols. Check the preserved raw file.")
    missing = sorted(set(symbols) - counts.keys())
    if missing:
        print("Warning, no bars returned for " + ", ".join(missing), file=sys.stderr)
    return {"rows": counts.total(), "rows_per_symbol": dict(counts), "missing_symbols": missing}


def quote(client: db.Historical, request: dict) -> Decimal:
    estimate = usd(str(client.metadata.get_cost(**request)))
    print(f"Estimated cost: ${estimate:f}")
    return estimate


def download(request: dict, folder: Path, max_usd: Decimal) -> None:
    raw = folder / "bars.dbn.zst"
    parquet = folder / "bars.parquet"
    manifest = folder / "manifest.json"
    folder.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents concurrent downloads of the same request.
    lock = folder / ".in-progress"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError(f"Request in progress or interrupted. Inspect {lock}") from None
    try:
        if raw.is_file() and parquet.is_file() and manifest.is_file():
            print("Already downloaded. No API call made.")
            return
        with TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp)
            if raw.is_file():
                print("Rebuilding Parquet from local DBN. No API call made.")
            else:
                if manifest.exists() or parquet.exists():
                    raise ValueError("Raw file missing from an existing download. Check the folder first.")
                client = historical_client()
                estimate = quote(client, request)
                if estimate > max_usd:
                    raise ValueError(f"Estimate exceeds the ${max_usd:f} limit. Download skipped.")
                receipt = {
                    "request": request,
                    "estimated_usd": str(estimate),
                    "requested_at_utc": datetime.now(UTC).isoformat(),
                }
                (folder / "request.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
                store = client.timeseries.get_range(**request, path=stage / raw.name)
                store.reader.close()  # Release the DBN file before renaming it on Windows.
                (stage / raw.name).rename(raw)
            summary = convert(raw, stage / parquet.name, request["symbols"])
            (stage / manifest.name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (stage / parquet.name).replace(parquet)
            (stage / manifest.name).replace(manifest)
            print(f"Saved {summary['rows']} bars to {parquet}")
    finally:
        lock.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "estimate", "download"], nargs="?", default="plan")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "daily.toml")
    parser.add_argument("--max-usd", help="Maximum accepted estimate for this download, in USD")
    args = parser.parse_args()
    if (args.action == "download") != (args.max_usd is not None):
        parser.error("--max-usd is required for download and only valid for download.")
    try:
        request = read_request(args.config)
        folder = output_folder(request)
        print(json.dumps(request, indent=2))
        print(f"UTC range includes start and excludes end.\nOutput folder: {folder}")
        if args.action == "estimate":
            quote(historical_client(), request)
        elif args.action == "download":
            download(request, folder, usd(args.max_usd))
    except (ValueError, OSError, db.BentoError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
