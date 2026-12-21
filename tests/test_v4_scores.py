"""V4 paired forecast scoring with generated predictions only."""

import unittest

import numpy as np
import pandas as pd

from v4_scores import bounds, decision, score


def direct_lower(base, joint, length, reps):
    """Rebuild the resampled timeline directly, including partial circular blocks."""
    n = len(base)
    starts = np.random.default_rng(410920 + length).integers(
        n, size=(reps, (n + length - 1) // length))
    gains = []
    for batch in np.array_split(starts, (reps + 255) // 256):
        indices = ((batch[:, :, None] + np.arange(length)) % n).reshape(len(batch), -1)[:, :n]
        gains.append(100 * (1 - joint[indices].sum(axis=1) / base[indices].sum(axis=1)))
    return np.quantile(np.concatenate(gains), .05, axis=0)


class BoundTests(unittest.TestCase):
    def test_paired_blocks_with_gaps_and_multiple_experiments(self):
        rng = np.random.default_rng(21)
        base = rng.uniform(.05, 2, (57, 3))
        base[[2, 15, 16, 43]] = 0
        joint = base * rng.uniform(.5, 1.4, base.shape)
        joint[:, 2] = base[:, 2]
        for actual, length in zip(bounds(base, joint, reps=1371), (4, 8)):
            expected = direct_lower(base, joint, length, 1371)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            self.assertEqual(actual[-1], 0.)

    def test_refuse_invalid_or_undefined_comparisons(self):
        a = np.ones((52, 1))
        for x, y in [(a[:-1], a[:-1]), (a, a[:-1]), (a[:, 0], a[:, 0]),
                     (-a, a), (a, -a), (a, a * np.nan), (a * np.inf, a), (0*a, a)]:
            with self.assertRaises(ValueError):
                bounds(x, y, reps=30)

    def test_strict_uncertainty_and_inclusive_practical_thresholds(self):
        for inputs, expected in [
                ((1., 5, True, .01, .01), (True, True)),
                ((.99999, 7, True, .01, .01), (True, False)),
                ((2., 4, True, .01, .01), (True, False)),
                ((2., 6, False, .01, .01), (True, False)),
                ((2., 7, True, 0., .01), (False, False)),
                ((2., 7, True, .01, 0.), (False, False))]:
            self.assertEqual(decision(*inputs), expected)


def forecasts():
    # Unequal fold sizes, multiple slots per day, gaps and changes in baseline error.
    days = pd.date_range("2012-01-02", "2018-12-24", freq="W-MON", tz="UTC").delete([6, 9, 17])
    index = days.repeat(np.where(days.year <= 2016, 4, 2))
    slot = pd.Series(index).groupby(index).cumcount().to_numpy()
    years = index.year.to_numpy()
    y = (np.arange(len(index)) % 3 == 0).astype(int)
    error = np.where(years <= 2016, .25, .375)
    other = np.where(years <= 2016, .125, np.where(years == 2017, error, .5))
    return pd.DataFrame(dict(day=index, slot=slot, y=y, p_climate=.5, p_nq=abs(y - error),
                             p_joint=abs(y - other), threshold_ticks=20 + slot, floor_bound=slot == 0,
                             train_days=300 + 50*(years - 2012), train_rows=1800 + 300*(years - 2012)))


class ScoreTests(unittest.TestCase):
    def test_pooled_gain_all_week_sums_and_annual_signs(self):
        f = forecasts()
        original = f.copy()
        s, annual, _ = score(f, 60)
        pd.testing.assert_frame_equal(original, f)
        self.assertEqual(annual.year.tolist(), list(range(2012, 2019)))
        self.assertEqual(annual.gain_pct.tolist()[:6], [75.]*5 + [0.])
        self.assertEqual(s["positive_years"], 5)
        self.assertEqual(s["rows"], len(f))
        self.assertEqual(s["days"], f.day.nunique())
        self.assertAlmostEqual(s["floor_rate"], f.slot.eq(0).mean())
        self.assertEqual(s["median_ticks"], f.threshold_ticks.median())
        weekly = f.set_index("day")
        base = ((weekly.y - weekly.p_nq)**2).resample("W-SUN").sum().to_numpy()
        joint = ((weekly.y - weekly.p_joint)**2).resample("W-SUN").sum().to_numpy()
        self.assertEqual(s["weeks"], len(base))
        self.assertAlmostEqual(s["gain_pct"], 100 * (1 - joint.sum() / base.sum()))
        self.assertNotAlmostEqual(s["gain_pct"], annual.gain_pct.mean())
        for length in (4, 8):
            low = direct_lower(base, joint, length, 9999)
            self.assertAlmostEqual(s[f"lower{length}_pct"], low, places=10)
        self.assertTrue(s["detect"] and s["advance"])
        tied, _, _ = score(f.assign(p_climate=f.p_nq), 60)
        self.assertTrue(tied["detect"])
        self.assertFalse(tied["advance"])

    def test_calibration_exact_edges_empty_bins_and_upper_endpoint(self):
        f = forecasts()
        f["p_joint"] = np.resize(np.arange(11) / 10, len(f))
        f["p_nq"] = .5
        _, _, bins = score(f, 60)
        self.assertEqual(len(bins), 20)
        nq = bins[bins.model.eq("NQ")]
        self.assertEqual(nq.rows.tolist(), [0]*5 + [len(f)] + [0]*4)
        self.assertTrue(nq[nq.rows == 0][["mean_probability", "event_rate"]].isna().all().all())
        joint = bins[bins.model.eq("NQ+ES+YM")]
        self.assertEqual(joint.rows.sum(), len(f))
        for i, row in enumerate(joint.itertuples()):
            keep = f.p_joint.eq(i / 10) | ((i == 9) & f.p_joint.eq(1))
            self.assertEqual(row.bin, f"{i*10}–{i*10+10}%")
            self.assertEqual(row.rows, keep.sum())
            self.assertAlmostEqual(row.mean_probability, f.p_joint[keep].mean())
            self.assertAlmostEqual(row.event_rate, f.y[keep].mean())

    def test_reject_out_of_period_missing_fold_duplicate_and_invalid_values(self):
        f = forecasts()
        for year in (2011, 2019):
            outside = f.iloc[:1].assign(day=pd.Timestamp(f"{year}-01-03", tz="UTC"))
            with self.assertRaises(ValueError):
                score(pd.concat([f, outside]).sort_values("day"), 60)
        for bad in [f.iloc[:0], f[f.day.dt.year != 2015], f.iloc[::-1],
                    pd.concat([f, f.iloc[-1:]]), f.assign(y=2), f.assign(p_joint=np.nan),
                    f.assign(p_nq=-.1), f.assign(p_climate=1.1), f.assign(p_nq=f.y)]:
            with self.assertRaises(ValueError):
                score(bad, 60)


if __name__ == "__main__":
    unittest.main()
