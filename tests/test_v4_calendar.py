"""V4 calendar checks with synthetic minute histories only."""

import unittest

import numpy as np
import pandas as pd

from v3_features import Audit
from v4_calendar import build, EXTRA_FEATURES, NQ_FEATURES


def fixture(n=61):
    days = pd.bdate_range("2018-01-02", periods=n, tz="UTC")
    local = days.tz_localize(None) + pd.Timedelta("9h30min")
    opens = local.tz_localize("America/New_York").tz_convert("UTC").as_unit("ns")
    bars = np.empty((n, 390, 5))
    bars[:] = [100, 102, 99, 100, 3]
    return Audit(days, opens, {s: bars.copy() for s in ("NQ", "ES", "YM")})


class EventCalendarTests(unittest.TestCase):
    def test_calendar_dst_nonoverlap_and_bounds(self):
        audit = fixture()
        for h in (15, 30, 60):
            with self.subTest(h=h):
                frame = build(audit, h)
                self.assertEqual(len(frame), 61 * (360 // h))
                self.assertEqual(frame.cutoff.iloc[0], pd.Timestamp("2018-01-02 15:00Z"))
                self.assertEqual(frame.end.iloc[-1].hour, 20)
                self.assertTrue((frame.end - frame.cutoff).eq(pd.Timedelta(minutes=h)).all())
                self.assertTrue((frame.cutoff - frame.available_at).eq(pd.Timedelta("5min")).all())
                self.assertTrue(frame.end.iloc[:-1].le(frame.cutoff.shift(-1).iloc[:-1]).all())
                self.assertEqual(frame.slot.max(), 360 // h - 1)
        for bad in [5, 120, 15.0]:
            with self.assertRaises(ValueError):
                build(audit, bad)
        audit.opens += pd.Timedelta(minutes=1)
        with self.assertRaises(ValueError):
            build(audit, 30)
        audit = fixture()
        audit.days = audit.days + pd.Timedelta(days=365)
        with self.assertRaises(ValueError):
            build(audit, 30)

    def test_floor_threshold_ties_both_directions_and_window_end(self):
        audit = fixture()
        bars = audit.bars["NQ"]
        bars[-1, 29, 1] = 900
        bars[-1, 59, 2] = 95
        bars[-1, 60, 1] = 105
        bars[-1, 90, 2] = 95.25
        rows = build(audit, 30)
        self.assertTrue(rows.iloc[:-12][["threshold_ticks", "floor_bound", "y"]].isna().all().all())
        last = rows.iloc[-12:]
        self.assertTrue(last.threshold_ticks.eq(20).all())
        self.assertTrue(last.floor_bound.eq(1).all())
        self.assertEqual(last.y.iloc[:3].tolist(), [1., 1., 0.])
        self.assertEqual(last.excursion_ticks.iloc[:3].tolist(), [20., 20., 19.])
        self.assertAlmostEqual(last.log_distance.iloc[0], np.log(5 / 100))
        self.assertAlmostEqual(last.log_distance_ratio.iloc[0], np.log(5 / 2))

    def test_median_uses_same_slot_past_only_and_last_observable_close(self):
        audit = fixture(62)
        bars = audit.bars["NQ"]
        bars[0, 30, 1] = 500  # expired by the most recent 60 observations
        bars[1:31, 30, 1] = 106
        bars[31:61, 30, 1] = 108
        bars[-1, 24] = [100, 101, 100, 101, 2]
        bars[-1, 25:30] = [500, 500, 500, 500, 3]
        bars[-1, 30:60] = [200, 207, 199, 200, 3]
        rows = build(audit, 30)
        # Median 7%, scaled with 101 and rounded up from 28.28 ticks.
        self.assertEqual(rows.threshold_ticks.iloc[-12], 29)
        self.assertEqual(rows.floor_bound.iloc[-12], 0.)
        self.assertEqual(rows.y.iloc[-12], 0.)
        self.assertEqual(rows.threshold_ticks.iloc[-11], 20)
        bars[-1, 24] = [100, 100, 100, 100, 2]
        first = build(audit, 30).iloc[-12]
        self.assertEqual(first.threshold_ticks, 28)
        self.assertEqual(first.y, 1.)

    def test_missing_history_and_independent_coverage(self):
        audit = fixture(93)
        audit.bars["NQ"][1:31] = np.nan
        audit.bars["NQ"][90] = np.nan
        audit.bars["YM"][80:86] = np.nan
        slots = build(audit, 60).iloc[::6].reset_index(drop=True)
        self.assertTrue(np.isnan(slots.y.iloc[90]))
        self.assertTrue(np.isnan(slots.y.iloc[91]))  # only 59 of prior 90
        self.assertEqual(slots.y.iloc[92], 0.)
        self.assertTrue(np.isnan(slots.NQ_log_rv_prev.iloc[91]))
        self.assertTrue(np.isfinite(slots.NQ_log_rv5.iloc[91]))
        self.assertTrue(np.isnan(slots.YM_log_rv5.iloc[86]))
        self.assertTrue(np.isfinite(slots.ES_log_rv5.iloc[86]))
        self.assertTrue(np.isfinite(slots.YM_log_rv5.iloc[91]))
        self.assertTrue(np.isnan(slots.YM_log_volume15.iloc[85]))

    def test_exclude_unseen_minutes_and_other_markets_from_threshold(self):
        audit = fixture(65)
        first = 60 * 24
        base = build(audit, 15)
        for bars in audit.bars.values():
            bars[60, 25:] = [200, 220, 199, 210, 900]
            bars[61:] = [230, 235, 228, 230, 1]
        modified = build(audit, 15)
        pd.testing.assert_frame_equal(base.iloc[:first], modified.iloc[:first])
        keep = base.columns.difference(["y", "excursion_ticks"])
        pd.testing.assert_series_equal(base[keep].iloc[first], modified[keep].iloc[first])
        self.assertNotEqual(base.y.iloc[first], modified.y.iloc[first])
        audit.bars["ES"][:] = np.nan
        audit.bars["YM"][:] = np.nan
        columns = ["y", "threshold_ticks", *NQ_FEATURES]
        pd.testing.assert_frame_equal(modified[columns], build(audit, 15)[columns])

    def test_predictors_against_individual_returns_and_overnight_roll(self):
        audit = fixture()
        bars = audit.bars["NQ"]
        for i in range(1, 6):
            # Price levels can change dramatically overnight. Only intraday returns count.
            bars[-1-i, :, :4] = i * 100
            bars[-1-i, 389] = [100*i, 101*i, 100*i, 101*i, 2]
        bars[-1, 9] = [100, 120, 100, 120, 2]
        bars[-1, 10] = [98, 102, 97, 99, 1]
        bars[-1, 24] = [100, 107, 100, 106, 5]
        audit.bars["ES"][-1, 24] = [100, 101, 95, 96, 7]
        rows = build(audit, 30)
        row = rows.iloc[-12]
        self.assertEqual((len(NQ_FEATURES), len(EXTRA_FEATURES)), (9, 16))
        self.assertTrue(np.isfinite(rows[NQ_FEATURES + EXTRA_FEATURES].iloc[-12:]).all().all())
        self.assertAlmostEqual(row.NQ_log_rv_prev, np.log(np.log(1.01)))
        self.assertAlmostEqual(row.NQ_log_rv5, np.log(np.log(1.01)))
        self.assertAlmostEqual(row.NQ_log_volume15, np.log(45))
        self.assertAlmostEqual(row.NQ_log_range15, np.log(np.log(107 / 97)))
        self.assertAlmostEqual(row.NQ_abs_ret15, np.log(106 / 98))
        self.assertAlmostEqual(row.ES_divergence, np.log(106 / 98) - np.log(96 / 100))
        short = np.log([99 / 98, 100 / 99, 106 / 100])
        today = np.log([120 / 100, 99 / 120, 100 / 99, 106 / 100])
        self.assertAlmostEqual(row.NQ_log_rv15, np.log(np.linalg.norm(short)))
        self.assertAlmostEqual(row.NQ_log_rv_today, np.log(np.linalg.norm(today)))
        self.assertAlmostEqual(row.YM_log_rv15, np.log(1e-8))


if __name__ == "__main__":
    unittest.main()
