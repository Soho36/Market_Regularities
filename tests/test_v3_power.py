"""Synthetic checks of the V3 design, power simulation and horizon choice."""

import unittest

import numpy as np
import pandas as pd

import v3_design as design
import v3_power as power


def calendar(h=60):
    dates = ["2010-06-07", "2015-12-30", *pd.bdate_range("2016-01-04", periods=80),
             "2018-12-31"]
    days = pd.DatetimeIndex(dates, tz="UTC").repeat(360 // h)
    slots = np.tile(np.arange(360 // h), len(dates))
    local = days.tz_localize(None) + pd.to_timedelta(600 + h * slots, unit="min")
    cutoff = local.tz_localize("America/New_York").tz_convert("UTC")
    rng = np.random.default_rng(42)
    ranks = {k: rng.normal(size=len(days)) for k in (*design.CONTROLS, "ES_ret")}
    return pd.DataFrame(dict(day=days, slot=slots, cutoff=cutoff,
                             available_at=cutoff - pd.Timedelta("5min"),
                             end=cutoff + pd.Timedelta(minutes=h),
                             y=rng.normal(size=len(days)), scale=rng.uniform(.01, .1, len(days)),
                             **ranks))


class DesignTests(unittest.TestCase):
    def test_calendar_boundaries(self):
        for horizon in (5, 15, 30, 60):
            design.validate(calendar(horizon), horizon)
        frame = calendar()
        future = frame.iloc[-6:].copy()
        for col in ["day", "cutoff", "end", "available_at"]:
            future[col] += pd.Timedelta(days=1)
        for bad in (frame.iloc[1:], frame.iloc[6:], frame.iloc[:-6],
                    pd.concat([frame, future]), frame.assign(slot=0),
                    frame.assign(available_at=frame.cutoff),
                    frame.assign(end=frame.end + pd.Timedelta("1min")),
                    frame.assign(cutoff=frame.cutoff + pd.Timedelta("1s"))):
            with self.assertRaises(ValueError):
                design.validate(bad, 60)
        with self.assertRaises(ValueError):
            design.validate(frame, 20)

    def test_baseline_and_week_indices(self):
        frame = calendar()
        base = design.baseline(frame, 6)
        self.assertEqual(base.shape, (len(frame), 16))
        np.testing.assert_array_equal(base[:6, :6], np.eye(6))
        np.testing.assert_array_equal(base[:6, 6:10], 0)
        np.testing.assert_array_equal(base[6, 6:10], [0, 1, 0, 0])
        np.testing.assert_array_equal(base[:, 10:15], frame[design.CONTROLS])
        np.testing.assert_allclose(base[:, -1], np.log(frame.scale))
        days = pd.Series(pd.to_datetime(["2016-12-30", "2017-01-02", "2017-01-05",
                                         "2017-01-16"], utc=True))
        np.testing.assert_array_equal(design.weeks(days), [0, 1, 1, 3])

    def test_measure_requires_entire_days_for_benchmark(self):
        frame = calendar()
        for i, (name, value) in enumerate([("NQ_ret", np.nan), ("ES_ret", np.inf),
                                           ("scale", 0), ("y", np.nan)]):
            frame.loc[12 + 6*i, name] = value
        rows = power.measure(frame, 60, reps=32)
        self.assertEqual({(r["family"], r["effect"]) for r in rows},
                         {(f, e) for f in (1, 18) for e in (0., .01, .02, .03, .05)})
        for row in rows:
            self.assertEqual((row["days"], row["rows"]), (77, 77*6))
            self.assertAlmostEqual(row["equivalent_n"], 1 / row["null_sd"]**2)
            self.assertLessEqual(row["joint"], min(row["lag4"], row["lag8"]))
        # Arbitrary changes to out-of-period and partial days cannot enter the pool.
        frame.loc[:35, "y"] *= 100
        self.assertEqual(rows, power.measure(frame, 60, reps=32))


class SimulationTests(unittest.TestCase):
    def test_whole_day_draws_against_full_ols_and_bartlett_matrix(self):
        rng = np.random.default_rng(4)
        days, slots, reps, seed = 63, 3, 67, 109
        n = days * slots
        week = np.arange(days) // 5
        week[20:] += 2  # retain unobserved calendar weeks as zero scores
        base = np.column_stack((np.tile(np.eye(slots), (days, 1)), rng.normal(size=n)))
        x = .7 * base[:, -1] + rng.normal(size=n)
        pool = rng.normal(size=(days, slots)) + np.arange(slots)
        actual, spread = power.simulate(base, x, pool, week, reps, seed)

        residual = x - base @ np.linalg.lstsq(base, x, rcond=None)[0]
        self.assertAlmostEqual(spread, np.sqrt(np.mean(residual**2)))
        full = np.column_stack((base, x / spread))
        noise = pool - pool.mean(axis=0)
        noise /= noise.std()
        starts = np.random.default_rng(seed).integers(days, size=(reps, 4))
        grid = np.arange(week.max()+1)
        distance = np.abs(grid[:, None] - grid)
        for i in [0, 1, 63, 64, 66]:
            indices = [(start+j) % days for start in starts[i] for j in range(20)][:days]
            y = noise[indices].ravel()
            beta = np.linalg.lstsq(full, y, rcond=None)[0]
            influence = np.linalg.pinv(full)[-1] * (y - full @ beta)
            scores = np.bincount(np.repeat(week, slots), weights=influence)
            expected = [beta[-1]]
            for lag in (4, 8):
                kernel = np.maximum(0, 1 - distance/(lag+1))
                expected.append(np.sqrt((scores @ kernel @ scores) * n/(n-full.shape[1])))
            np.testing.assert_allclose(actual[i], expected, atol=1e-12, rtol=1e-12)

    def test_rejects_insufficient_or_singular_designs(self):
        rng = np.random.default_rng(33)
        base, x = np.ones((80, 1)), rng.normal(size=80)
        pool, week = rng.normal(size=(40, 2)), np.arange(40) // 4
        for bad in [(np.column_stack((base, base)), x, pool, week),
                    (base, np.ones(80), pool, week), (base[:-1], x, pool, week),
                    (base, x, pool, week[::-1]), (base[:-2], x[:-2], pool[:-1], week[:-1])]:
            with self.assertRaises(ValueError):
                power.simulate(*bad, reps=4, seed=7)

    def test_selection_gates_both_lags_then_breaks_ties_by_duration(self):
        rows = []
        for h, p4, p8, joint in [(5, .066, .04, .99), (15, .04, .066, .85),
                                 (30, .065, .065, .7), (60, .03, .05, .7)]:
            rows.extend([dict(horizon=h, effect=0, family=1, lag4=p4, lag8=p8),
                         dict(horizon=h, effect=.02, family=1, joint=joint),
                         dict(horizon=h, effect=.02, family=18, joint=5/h),
                         dict(horizon=h, effect=.03, family=1, joint=5/h)])
        table = pd.DataFrame(rows)
        self.assertEqual(power.select(table), 60)
        table.loc[table.horizon.eq(60), "lag8"] = .066
        self.assertEqual(power.select(table), 30)
        for bad in [table.assign(lag4=.07), table.iloc[1:], pd.concat([table, table.iloc[:1]])]:
            with self.assertRaises(ValueError):
                power.select(bad)


if __name__ == "__main__":
    unittest.main()
