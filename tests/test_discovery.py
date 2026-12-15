import unittest

import numpy as np
import pandas as pd

from discovery_stats import block_weights, bootstrap, contrasts, holm, rates, summarize_draws, week_counts
from run_discovery import eligible_rows


def observations():
    dates = pd.date_range("2018-01-01", periods=140, tz="UTC")
    days = dates[dates.day_of_week.isin([2, 3, 4])]
    return pd.DataFrame(dict(test_id="x", cutoff=days,
                             bucket=np.repeat(["high", "low", "middle", "high"], 15),
                             up=(np.arange(len(days)) % 7 < 3).astype(int)))


class DiscoveryTests(unittest.TestCase):
    def test_equal_weight_weekdays_and_baseline(self):
        rows = observations()
        rows["up"] = ((rows.cutoff.dt.day_of_week == 2) & (rows.bucket == "high")).astype(int)
        rows = rows.drop([1, 2, 4, 5])
        stats, _ = rates(rows)
        self.assertAlmostEqual(stats.delta_pp.item(), 100 / 3)
        self.assertAlmostEqual(stats.baseline_rate.item(), 1 / 6)
        self.assertTrue(rates(rows[rows.cutoff.dt.day_of_week != 4])[0].delta_pp.isna().all())

    def test_holm_includes_untested_slots(self):
        np.testing.assert_allclose(holm([0.04, np.nan, 0.003, 0.02]), [0.08, 1, 0.012, 0.06])

    def test_circular_blocks_trim(self):
        starts = np.array([[8, 2, 5], [0, 7, 9]])
        weights = block_weights(starts, 10, 4)
        for row, counts in zip(starts, weights):
            literal = [(s+i) % 10 for s in row for i in range(4)][:10]
            np.testing.assert_array_equal(counts, np.bincount(literal, minlength=10))

    def test_joint_draws_reproduce_literal_resampling(self):
        one = observations()
        rows = pd.concat([one, one.assign(test_id="y", up=1-one.up)], ignore_index=True)
        stats, _ = rates(rows)
        cube = week_counts(rows, stats.index)
        grid = np.random.default_rng(42).integers(20, size=(100, 5))
        draws = []
        for starts in grid:
            weeks = [(s+j) % 20 for s in starts for j in range(4)]
            draws.append(contrasts(cube[weeks].sum(axis=0)))
        result = bootstrap(cube, stats.delta_pp, length=4, replicates=100, seed=42)
        for i in range(2):
            expected = summarize_draws(np.array(draws)[:, i], stats.delta_pp.iloc[i])
            np.testing.assert_allclose(result.iloc[i], expected)

    def test_undefined_draws(self):
        self.assertEqual(summarize_draws(np.array([1., np.nan]), 1.)[2], 1.)
        self.assertAlmostEqual(summarize_draws(np.array([1.]*19+[np.nan]), 1.)[2], 2/21)

    def test_discovery_end_and_timing(self):
        tests = pd.DataFrame([dict(test_id="x", source="futures", family="candle", discovery=60,
                                   discovery_end_exclusive="2019-01-01")])
        plan = dict(lag_days=2, buffer_hours=1, tail_fraction=.2, minimum_per_tail=10)
        pairs = observations()
        pairs["source_day"] = pairs.cutoff - pd.Timedelta(days=2)
        pairs["available_at"] = pairs.source_day + pd.Timedelta(hours=25)
        pairs["percentile"] = pairs.bucket.map(dict(high=.8, low=.2, middle=.5))
        self.assertEqual(len(eligible_rows(pairs, tests, plan)[0]), 60)
        with self.assertRaisesRegex(ValueError, "timing"):
            eligible_rows(pairs.assign(available_at=pairs.cutoff), tests, plan)
        with self.assertRaisesRegex(ValueError, "outside discovery"):
            eligible_rows(pairs.assign(cutoff=pairs.cutoff+pd.Timedelta(days=365)), tests, plan)
