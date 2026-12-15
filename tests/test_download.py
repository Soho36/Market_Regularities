"""Exercise the real SDK and Parquet writer without any network requests."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import databento_dbn as dbn
import pyarrow.parquet as pq
import requests
import zstandard

import download


CONFIG = """dataset = "XNAS.ITCH"
schema = "ohlcv-1d"
symbols = ["NVDA", "MSFT", "AAPL"]
start = 2024-01-01
end = 2024-02-01
"""


def sample():
    start, end = date(2024, 1, 1), date(2024, 2, 1)
    timestamp = 1704153600 * 10**9  # 2024-01-02 UTC
    mappings = [
        SimpleNamespace(raw_symbol=name, intervals=[
            SimpleNamespace(start_date=start, end_date=end, symbol=str(i))
        ])
        for i, name in enumerate(["AAPL", "MSFT", "NVDA"], 1)
    ]
    header = dbn.Metadata(
        dataset="XNAS.ITCH", start=timestamp - 86400 * 10**9,
        stype_in=dbn.SType.RAW_SYMBOL, stype_out=dbn.SType.INSTRUMENT_ID,
        schema=dbn.Schema.OHLCV_1D, mappings=mappings,
    )
    records = [
        dbn.OHLCVMsg(dbn.RType.OHLCV_1D, 2, i, timestamp,
                     100_000_000_000, 102_000_000_000, 99_000_000_000,
                     101_000_000_000, 123)
        for i in range(1, 4)
    ]
    return zstandard.compress(bytes(header) + b"".join(map(bytes, records)))


def response(payload, *, stream=False):
    result = requests.Response()
    result.status_code = 200
    result.raw = io.BytesIO(payload)
    if not stream:
        # requests eagerly buffers a non-streaming metadata response.
        _ = result.content
    return result


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.config = self.folder / "daily.toml"
        self.config.write_text(CONFIG, encoding="utf-8")
        self.request = download.read_request(self.config)
        self.enterContext(patch.dict(os.environ, DATABENTO_API_KEY="offline-test"))
        self.post = self.enterContext(patch("requests.post"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def fetch(self):
        download.download(self.request, self.folder, Decimal("0.01"))

    def test_cli_plan_and_estimate_never_download(self):
        self.post.return_value = response(b"0.001")
        for action, calls in [("plan", 0), ("estimate", 1)]:
            with patch.object(sys, "argv", ["download.py", action, "--config", str(self.config)]):
                self.assertEqual(download.main(), 0)
            self.assertEqual(self.post.call_count, calls)
        self.assertTrue(self.post.call_args.kwargs["url"].endswith("metadata.get_cost"))

    def test_invalid_requests(self):
        for config in [CONFIG.replace("2024-02-01", "2024-01-01"),
                       CONFIG.replace("NVDA", "ALL_SYMBOLS"),
                       CONFIG.replace("NVDA", "AAPL"),
                       CONFIG.replace("ohlcv-1d", "trades")]:
            self.config.write_text(config, encoding="utf-8")
            with self.assertRaises(ValueError):
                download.read_request(self.config)
        for value in ["-1", "nan", "inf", "invalid"]:
            with self.assertRaises(ValueError):
                download.usd(value)

    def test_budget(self):
        self.post.return_value = response(b"0.010001")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.fetch()
        self.assertEqual(self.post.call_count, 1)
        self.assertFalse((self.folder / "bars.dbn.zst").exists())

    def test_continuous_config_and_quote(self):
        self.config.write_text(CONFIG + 'stype_in = "continuous"\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "continuous contract"):
            download.read_request(self.config)
        req = download.read_request(download.ROOT / "config" / "futures.toml")
        self.assertIn("NQ.v.0", req["symbols"])
        self.post.return_value = response(b"0.99")
        download.quote(download.historical_client(), req)
        self.assertEqual(self.post.call_args.kwargs["data"]["stype_in"], "continuous")

    def test_explicit_raw_keeps_cache(self):
        self.config.write_text(CONFIG + 'stype_in = "raw_symbol"\n', encoding="utf-8")
        self.assertEqual(download.read_request(self.config), self.request)

    def test_download_and_repeat(self):
        payload = sample()
        self.post.side_effect = [response(b"0.01"), response(payload, stream=True)]
        self.fetch()
        self.fetch()
        self.assertEqual(self.post.call_count, 2)
        quote, stream = self.post.call_args_list
        for key in self.request:
            self.assertEqual(quote.kwargs["data"][key], stream.kwargs["data"][key])
        self.assertEqual((self.folder / "bars.dbn.zst").read_bytes(), payload)
        bars = pq.read_table(self.folder / "bars.parquet")
        self.assertEqual(bars["symbol"].to_pylist(), ["AAPL", "MSFT", "NVDA"])
        self.assertEqual(bars["close"].to_pylist(), [101.0] * 3)
        self.assertEqual(bars["ts_event"].type.tz, "UTC")
        summary = json.loads((self.folder / "manifest.json").read_text())
        self.assertEqual(summary["rows"], 3)
        self.assertEqual(summary["missing_symbols"], [])

    def test_conversion_retry_is_local(self):
        self.post.side_effect = [response(b"0"), response(sample(), stream=True)]
        with patch.object(download, "convert", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.fetch()
        self.assertFalse((self.folder / "manifest.json").exists())
        self.assertTrue((self.folder / "bars.dbn.zst").is_file())
        self.fetch()
        self.assertTrue((self.folder / "bars.parquet").is_file())
        self.assertEqual(self.post.call_count, 2)

    def test_failed_transfer_is_not_published(self):
        self.post.side_effect = [response(b"0"), requests.ConnectionError()]
        with self.assertRaises(requests.ConnectionError):
            self.fetch()
        for name in ["bars.dbn.zst", "bars.parquet", "manifest.json", ".in-progress"]:
            self.assertFalse((self.folder / name).exists())

    def test_concurrent_request_blocked(self):
        (self.folder / ".in-progress").touch()
        with self.assertRaisesRegex(ValueError, "in progress"):
            self.fetch()
        self.post.assert_not_called()

    def test_missing_symbol_is_reported(self):
        self.request["symbols"].append("TEST")
        self.post.side_effect = [response(b"0"), response(sample(), stream=True)]
        with redirect_stderr(io.StringIO()) as errors:
            self.fetch()
        self.assertIn("TEST", errors.getvalue())
        summary = json.loads((self.folder / "manifest.json").read_text())
        self.assertEqual(summary["missing_symbols"], ["TEST"])
