"""Synthetic confirmation cases. These tests never access historical outcomes."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import confirmation_v2 as cf
from nq_sessions import bounded_records


def example():
    rng = np.random.default_rng(536)
    days = pd.bdate_range("2019-01-01", "2024-12-31", tz="UTC")
    frame = pd.DataFrame(rng.normal(size=(len(days), len(cf.BASE))), columns=cf.BASE)
    frame["constant"] = 1.
    for i, col in enumerate(cf.BASE[1:5], 1):
        frame[col] = (days.day_of_week == i).astype(float)
    frame["day"] = days
    frame["source_day"] = days - pd.offsets.BDay(1)
    frame["market_open"] = days + pd.Timedelta(hours=14, minutes=30)
    frame["available_at"] = frame.source_day + pd.Timedelta(hours=25)
    frame["test_id"] = cf.COPPER
    frame["percentile"] = rng.random(len(days))
    frame["target"] = 1.5 * (frame.percentile - .5) + rng.normal(size=len(days))
    return frame


class ConfirmationTests(unittest.TestCase):
    def test_strict_gate(self):
        row = dict(decision="survives", gain_pct=.03, slope=.01, p_4w=.05, p_8w=.05)
        self.assertEqual(cf.decision(row), "confirmed")
        for key, value in [("p_4w", .0500001), ("p_8w", .0500001), ("gain_pct", 0), ("slope", -.2)]:
            self.assertEqual(cf.decision({**row, key:value}), "failed")
        for key, value in [("gain_pct", np.nan), ("decision", "few_folds"), ("p_8w", np.nan)]:
            self.assertEqual(cf.decision({**row, key:value}), "inconclusive")

    def test_forecast_window_and_sign(self):
        x = example()
        result, years = cf.evaluate(x)
        self.assertEqual(result["decision"], "confirmed")
        self.assertEqual(result["p_4w"], result["holm_4w"])
        self.assertEqual(years.year.tolist(), [2022, 2023, 2024])
        self.assertEqual(years.training.iloc[0], x.day.lt(cf.STOP).sum())
        self.assertEqual(result["n"], years.evaluated.sum())
        self.assertAlmostEqual(result["gain_pct"], 100*(1-years.extended_sse.sum()/years.baseline_sse.sum()))
        x.loc[x.day.dt.year.eq(2024), "target"] *= -1
        _, later = cf.evaluate(x)
        pd.testing.assert_series_equal(years.trained_slope, later.trained_slope)
        x.loc[x.day.dt.year.lt(2024), "target"] *= -1
        self.assertEqual(cf.evaluate(x)[0]["decision"], "failed")
        self.assertEqual(cf.evaluate(x.iloc[:800])[0]["decision"], "inconclusive")

    def test_rejects_late_or_other_rows(self):
        x = example()
        for col, value in [("day", cf.CONFIRM_END), ("test_id", "unregistered"),
                           ("source_day", cf.STOP), ("available_at", cf.CONFIRM_END)]:
            bad = x.copy()
            bad.loc[bad.index[-1], col] = value
            with self.assertRaises(ValueError):
                cf.evaluate(bad)
        with self.assertRaises(ValueError):
            cf.copper_source(cf.CONFIRM_END + cf.DAY)
        with self.assertRaises(ValueError):
            cf.source_data("futures", end=cf.CONFIRM_END, symbol="NQ.v.0")

    def test_archive_boundary(self):
        dates = [cf.STOP - cf.DAY, cf.STOP, cf.CONFIRM_END - cf.DAY, cf.CONFIRM_END]
        records = np.array([(day.value, idx) for idx, day in enumerate(dates)],
                           dtype=[("ts_event", "u8"), ("value", "i8")])
        self.assertEqual(len(bounded_records(records, cf.STOP)), 1)
        self.assertEqual(len(bounded_records(records, cf.CONFIRM_END)), 3)
        with self.assertRaises(ValueError):
            bounded_records(records, cf.CONFIRM_END + cf.DAY)

    def test_lock_and_cached_run(self):
        pairs = example()
        bars = pairs.assign(contract="A", roll=False, minutes=390, status="ok")
        with tempfile.TemporaryDirectory() as tmp, patch.object(cf, "ROOT", Path(tmp)), \
                patch.object(cf, "LOCK", Path(tmp)/"test.lock.json"), \
                patch.object(cf, "history", return_value=(None, {"digest":"test"})), \
                patch.object(cf, "extend", return_value=(bars, pairs, {})) as read:
            receipt = dict(files=cf.freeze_files(), survivors={cf.COPPER:1})
            cf.LOCK.write_text(json.dumps(receipt), encoding="utf-8")
            with patch.object(cf, "freeze_files", return_value={}):
                with self.assertRaises(ValueError):
                    cf.run(None, None, None, None)
                read.assert_not_called()
            with patch("builtins.print"):
                out = cf.run(None, None, None, None)
                self.assertEqual(cf.run(None, None, None, None), out)
                (out/"results.csv").write_text("changed")
                with self.assertRaises(ValueError):
                    cf.run(None, None, None, None)
                read.assert_called_once()
