"""Synthetic tests for the intraday discovery feature calendar."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import v3_features as vf


def sample(days):
    days = pd.DatetimeIndex(days, tz="UTC")
    opens = (days.tz_localize(None) + pd.Timedelta("9h30min")).tz_localize("America/New_York")
    values = np.empty((len(days), 390, 5))
    values[:] = [100, 103, 99, 101, 2]
    return vf.Audit(days, opens.tz_convert("UTC"), {s: values.copy() for s in vf.SYMBOLS})


def files(folder):
    audit = sample(["2018-03-09", "2018-03-12"])
    grid, minutes = [], []
    for symbol in vf.SYMBOLS:
        for i, day in enumerate(audit.days):
            contract = f"{symbol}H8"
            gap = symbol == "YM" and i == 0
            grid.append(dict(day=day, market_open=audit.opens[i], symbol=symbol,
                             contract=contract, status="missing" if gap else "ok"))
            if not gap:
                bars = pd.DataFrame(audit.bars[symbol][i], columns=vf.OHLCV)
                minutes.append(bars.assign(day=day, symbol=symbol, minute=np.arange(390), contract=contract))
    pd.DataFrame(grid).to_csv(folder / "audit.csv", index=False)
    df = pd.concat(minutes, ignore_index=True)
    df.to_parquet(folder / "minutes.parquet", index=False)
    return df


class IntradayCalendarTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.minutes = files(self.folder)

    def test_dst_gaps_and_nonoverlap(self):
        audit = vf.load_audit(self.folder)
        for horizon in vf.HORIZONS:
            with self.subTest(horizon=horizon):
                rows = vf.from_audit(audit, horizon)
                n = 360 // horizon
                self.assertEqual(len(rows), n * 2)
                self.assertEqual(rows.cutoff.iloc[0], pd.Timestamp("2018-03-09 15:00Z"))
                self.assertEqual(rows.cutoff.iloc[n], pd.Timestamp("2018-03-12 14:00Z"))
                self.assertEqual(rows.end.iloc[-1], pd.Timestamp("2018-03-12 20:00Z"))
                self.assertTrue((rows.cutoff - rows.available_at).eq(pd.Timedelta("5min")).all())
                self.assertTrue(rows.end.iloc[:-1].le(rows.cutoff.shift(-1).iloc[:-1]).all())
                self.assertTrue(rows.YM_raw_ret.iloc[:n].isna().all())
                self.assertTrue(rows.YM_raw_ret.iloc[n:].notna().all())
                self.assertTrue(rows.y_raw.notna().all())
                self.assertTrue(rows.y.isna().all())
        with self.assertRaises(ValueError):
            vf.from_audit(audit, 20)

    def test_bad_minutes_rejected(self):
        for name, value in [("minute", 1), ("contract", "NQM8"), ("volume", 0), ("close", 999)]:
            with self.subTest(name=name):
                bars = self.minutes.copy()
                bars.loc[0, name] = value
                bars.to_parquet(self.folder / "minutes.parquet", index=False)
                with self.assertRaises(ValueError):
                    vf.build(self.folder, 5)

    def test_missing_session_and_future_rejected(self):
        grid = pd.read_csv(self.folder / "audit.csv")
        for bad in (grid.iloc[:-1], grid.assign(day="2019-01-02"), grid.assign(market_open=grid.day)):
            bad.to_csv(self.folder / "audit.csv", index=False)
            with self.assertRaises(ValueError):
                vf.load_audit(self.folder)
        with self.assertRaises(ValueError):
            vf.from_audit(sample(["2019-01-02"]), 60)


class IntradayFeatureTests(unittest.TestCase):
    def test_clock_boundaries_and_same_slot_ranks(self):
        audit = sample(pd.bdate_range("2018-01-02", periods=61))
        for bars in audit.bars.values():
            # The first window uses minutes 10 through 24 and excludes 25 through 29.
            bars[-1, 10] = [98, 102, 97, 99, 1]
            bars[-1, 24] = [101, 107, 100, 106, 5]
            bars[-1, 25:30] = [5, 600, 4, 500, 300]
            bars[-1, 30] = [95, 101, 95, 99, 2]
            bars[-1, 59] = [100, 104, 100, 104, 2]
        raw = vf._raw(audit.bars["ES"], 30)
        for field, expected in dict(ret=np.log(106/98), range=np.log(107/97), upper=.1,
                                    lower=.1, volume=32.).items():
            self.assertAlmostEqual(raw[field][-1, 0], expected)
        rows = vf.from_audit(audit, 30)
        self.assertTrue(rows.ES_ret.iloc[:-12].isna().all())
        first = rows.iloc[-12]
        self.assertAlmostEqual(first.ES_ret, np.sqrt(3))
        self.assertAlmostEqual(first.ES_upper, -np.sqrt(3))
        self.assertAlmostEqual(first.y_raw, np.log(104/95))
        self.assertAlmostEqual(first.scale, np.log(101/100))
        self.assertAlmostEqual(first.y, np.log(104/95) / np.log(101/100))
        self.assertEqual(rows.iloc[-1].ES_volume, 0.)
        # All prior dates are different in another slot, but tied within that slot.
        audit.bars["ES"][:, 70:85, 4] = 900
        self.assertEqual(vf.from_audit(audit, 30).iloc[-10].ES_volume, 0.)

    def test_history_expiry_matches_reference(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(130, 4))
        values[5:36, 0] = np.nan
        values[:, 1] = 0
        values[:, 2] = np.nan
        values[::4, 3] = np.nan
        expected = np.full_like(values, np.nan)
        for i in range(len(values)):
            for j in range(values.shape[1]):
                x = values[max(0, i-90):i, j]
                valid = x[np.isfinite(x)][-60:]
                if len(valid) == 60 and np.any(valid):
                    expected[i, j] = np.sqrt(np.mean(valid**2))
        np.testing.assert_allclose(vf._scale(values), expected)

    def test_future_and_other_markets_do_not_change_ranks(self):
        audit = sample(pd.bdate_range("2018-01-02", periods=96))
        audit.bars["RTY"][5:36] = np.nan
        audit.bars["YM"][-1, 10:25] = [100, 100, 100, 100, 1]
        rows = vf.from_audit(audit, 15)
        self.assertTrue(np.isnan(rows.RTY_ret.iloc[90*24]))
        self.assertTrue(np.isfinite(rows.ES_ret.iloc[90*24]))
        self.assertTrue(np.isnan(rows.YM_lower.iloc[-24]))
        self.assertTrue(np.isfinite(rows.YM_ret.iloc[-24]))
        for bars in audit.bars.values():
            bars[-1, 25:] = [160, 170, 135, 140, 180]
        changed = vf.from_audit(audit, 15)
        pd.testing.assert_frame_equal(rows.iloc[:-24], changed.iloc[:-24])
        keep = rows.columns.difference(["y_raw", "y"])
        pd.testing.assert_series_equal(rows.iloc[-24][keep], changed.iloc[-24][keep])
        self.assertNotEqual(rows.iloc[-24].y, changed.iloc[-24].y)
