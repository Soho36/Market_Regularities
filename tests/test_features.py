import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from build_features import annual_ranges, load_discovery, summarize
from feature_plan import PLAN, enumerate_plan, read_toml
from features import calculate, past_percentiles, raw_feature, regular_bars


def sample(count=36):
    dates = pd.date_range("2018-01-01", periods=count, tz="UTC")
    price = np.arange(count, dtype=float) + 10
    return pd.DataFrame(dict(
        source_day=dates, dataset="GLBX.MDP3", symbol="NQ.v.0",
        available_at=dates + pd.Timedelta(hours=25), day_type="regular",
        instrument_id=1, contract_changed=False, status="ok",
        open=price, high=price + 3, low=price - 1, close=price + 2,
    ))


class FeatureTests(unittest.TestCase):
    def test_every_formula(self):
        bars = regular_bars(sample(6))
        for name, window, extra, expected in [
            ("log_return", 5, 1, np.log(17 / 12)),
            ("mean_range", 5, 0, np.mean(np.log(np.arange(14, 19) / np.arange(10, 15)))),
            ("body", 1, 0, 0.5), ("upper_wick", 1, 0, 0.25),
            ("lower_wick", 1, 0, 0.25), ("close_location", 1, 0, 0.75),
            ("channel_position", 5, 1, (17 - 9) / (17 - 9)),
            ("mean_distance", 5, 1, 17 / 14 - 1), ("signed_streak", 5, 0, 5),
        ]:
            with self.subTest(name=name):
                result = raw_feature(bars, name, window, window + extra)
                self.assertAlmostEqual(result[-1], expected)
                self.assertTrue(np.isnan(result[:window + extra - 1]).all())

    def test_streak_doji_and_down(self):
        s = sample(10)
        s.loc[5, "close"] = s.loc[5, "open"]
        s.loc[6:, "close"] = s.loc[6:, "open"] - 0.5
        np.testing.assert_array_equal(raw_feature(regular_bars(s), "signed_streak", 5, 5)[4:],
                                      [5, 0, -1, -2, -3, -4])

    def test_undefined_values_and_breakout(self):
        s = sample(6)
        s.loc[:4, ["open", "high", "low", "close"]] = 3
        bars = regular_bars(s)
        self.assertTrue(np.isnan(raw_feature(bars, "body", 1, 1)[0]))
        self.assertTrue(np.isnan(raw_feature(bars, "channel_position", 5, 6)[5]))
        self.assertEqual(raw_feature(bars, "mean_range", 1, 1)[0], 0)
        s.loc[0, "low"] = 2
        self.assertGreater(raw_feature(regular_bars(s), "channel_position", 5, 6)[5], 1)
        s.loc[0, ["low", "close"]] = -1
        self.assertTrue(np.isnan(raw_feature(regular_bars(s), "log_return", 5, 6)[5]))
        s.loc[2, "high"] = np.inf
        self.assertTrue(np.isnan(raw_feature(regular_bars(s), "signed_streak", 5, 5)[5]))

    def test_sunday_roll_and_switch_back(self):
        s = sample(9)
        s.loc[[5, 6], "day_type"] = "weekend"
        s.loc[6, "instrument_id"] = 2
        s.loc[7:, "instrument_id"] = 2
        bars = regular_bars(s)
        self.assertTrue(np.isnan(raw_feature(bars, "log_return", 1, 2)[5]))
        self.assertTrue(np.isfinite(raw_feature(bars, "log_return", 1, 2)[6]))
        s.loc[7:, "instrument_id"] = 1
        self.assertFalse(regular_bars(s).usable.iloc[5])

    def test_quality_gap(self):
        s = sample(9)
        s.loc[3, "status"] = "quality"
        value = raw_feature(regular_bars(s), "log_return", 3, 4)
        self.assertTrue(np.isnan(value[:7]).all())
        self.assertTrue(np.isfinite(value[7:]).all())
        with self.assertRaisesRegex(ValueError, "calendar date"):
            regular_bars(s.drop(index=3))

    def test_midrank_latest_valid_expiry(self):
        x = [2, 1, 2, np.nan, 2, 3, np.nan, np.nan, 4]
        ranks = past_percentiles(x, 3, 4)
        np.testing.assert_allclose(ranks, [np.nan] * 4 + [2/3, 1, np.nan, np.nan, np.nan])
        self.assertEqual(past_percentiles([1, 8, 8, 8], 2, 4)[-1], 0.5)
        self.assertEqual(past_percentiles([5] * 253, 252, 504)[-1], 0.5)

    def test_future_changes_leave_all_prefixes_unchanged(self):
        plan = read_toml(PLAN)
        tests = enumerate_plan(plan).query("symbol == 'NQ.v.0'")
        s = sample(325)
        original = calculate(s, tests, plan)
        s.loc[300:, ["high", "close"]] += 500
        s.loc[303:, "instrument_id"] = 2
        altered = calculate(s, tests, plan)
        before = original.source_day < s.source_day.iloc[300]
        pd.testing.assert_frame_equal(original[before], altered[before])
        self.assertEqual(original.loc[before & original.percentile.notna(), "test_id"].nunique(), 17)

    def test_support_floors(self):
        dates = pd.date_range("2018-01-01", periods=100, tz="UTC")
        cutoffs = np.tile(dates[2:5].to_numpy(), 20)
        pairs = pd.DataFrame(dict(test_id="x", cutoff=cutoffs, bucket=["low"]*30 + ["high"]*30))
        tests = pd.DataFrame([dict(test_id="x", source="futures", family="candle", discovery=60)])
        self.assertTrue(summarize(pairs, tests, 30)[0].support_ok.item())
        pairs["cutoff"] = dates[2]
        self.assertFalse(summarize(pairs, tests, 30)[0].support_ok.item())

    def test_range_summary_separates_warmup_and_years(self):
        frame = pd.DataFrame(dict(
            source_day=pd.date_range("2017-12-30", periods=4, tz="UTC"),
            test_id=["v1/GLBX.MDP3/NQ.v.0/mean_range/1"]*3 + ["v1/GLBX.MDP3/NQ.v.0/body/1"],
            value=[0.01, 0.03, 0.04, 0.75], percentile=[np.nan, 0.4, 0.7, 0.8],
        ))
        result = annual_ranges(frame)
        self.assertEqual(result.valid_days.tolist(), [2, 1])
        self.assertEqual(result.ranked_days.tolist(), [1, 1])
        np.testing.assert_allclose(result.median_log_range, [0.02, 0.04])
        np.testing.assert_allclose(result.median_percentile, [0.4, 0.7])

    def test_discovery_end_uses_target_not_source_day(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sync").mkdir()
            g = sample(4)
            g["source_file"] = "futures"
            g["source_day"] = pd.date_range("2018-12-29", periods=4, tz="UTC")
            g["available_at"] = g.source_day + pd.Timedelta(hours=25)
            g["cutoff"] = g.source_day + pd.Timedelta(days=2)
            g["primary_pair"] = False
            g.to_parquet(root / "sync/source_calendar.parquet")
            g.to_parquet(root / "sync/lag2.parquet")
            g.rename(columns={"source_day": "ts_event"}).to_parquet(root / "futures.parquet")
            bars, pairs = load_discovery(root, "futures", read_toml(PLAN))
            self.assertEqual(len(bars), 1)
            self.assertTrue(pairs.empty)
