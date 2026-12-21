import unittest
from math import atan, erfc, pi, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from calibration_v2 import placebo, summarize
from direction_v2 import build, check
from nq_sessions import STOP, choose
from run_v2 import screen
from simulate_power import simulate
from v2_calendar import BASE, ENDS, align, targets
from v2_stats import critical, fit, fixed_b, forecasts, pvalue, student_p


def sessions():
    days = pd.bdate_range("2018-02-01", periods=48, tz="UTC", name="day")
    start = (days.tz_localize(None) + pd.Timedelta("9h30min")).tz_localize("America/New_York")
    return pd.DataFrame(dict(day=days, market_open=start.tz_convert("UTC"),
                             market_close=(start + pd.Timedelta("390min")).tz_convert("UTC"),
                             open=100., high=105., low=95., close=100+np.sin(np.arange(len(days))),
                             status="ok", contract="NQH8", roll=False))


class SessionTests(unittest.TestCase):
    def test_select_previous_full_leader(self):
        schedule = sessions().iloc[:4].set_index("day")[["market_open", "market_close"]]
        schedule["condition"] = "available"
        bars = pd.DataFrame(dict(day=schedule.index.repeat(2), contract=["A", "B"]*4,
                                 volume=[50, 10, 1, 200, 1, 500, 60, 10],
                                 valid=True, slot=0, minutes=[390]*5 + [389, 390, 390],
                                 open=100., high=105., low=99., close=102.))
        selected = choose(bars, schedule)
        self.assertEqual(selected.contract.iloc[1:].tolist(), ["A", "B", "A"])
        self.assertEqual(selected.status.tolist(), ["no_previous_leader", "ok", "incomplete", "ok"])
        self.assertTrue(selected.roll.iloc[2])
        self.assertTrue(np.isnan(selected.close.iloc[2]))

    def test_dst_monday_and_availability(self):
        c = targets(sessions())
        self.assertEqual(set(c.market_open.dt.hour), {13, 14})
        monday = c[c.ready & c.day.dt.day_of_week.eq(0)].iloc[-1]
        self.assertEqual(monday.source_day.day_of_week, 4)
        src = pd.DataFrame(dict(test_id=["one"], source_day=[monday.source_day], percentile=[.5],
                                available_at=[monday.source_day + pd.Timedelta("25h")]))
        self.assertEqual(align(src, c, ENDS["futures"]).day.tolist(), [monday.day])
        src["available_at"] = monday.market_open
        with self.assertRaises(ValueError):
            align(src, c, ENDS["futures"])

    def test_past_only_scale_and_future_perturbation(self):
        df = sessions()
        c = targets(df)
        self.assertEqual(c.ready.idxmax(), 20)
        expected = np.sqrt(np.mean(np.log(df.close[:20]/100)**2))
        self.assertAlmostEqual(c.scale[20], expected)
        df.loc[30:, "close"] = 103.
        other = targets(df)
        pd.testing.assert_frame_equal(c.iloc[:30], other.iloc[:30])
        pd.testing.assert_frame_equal(c.loc[:30, BASE], other.loc[:30, BASE])
        df.loc[10:22, "status"] = "quality"
        self.assertFalse(targets(df).ready[30])

    def test_cutoff(self):
        df = sessions()
        df.loc[47, "day"] = ENDS["bitcoin"]
        with self.assertRaises(ValueError):
            targets(df)


class RegressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.base = np.column_stack((np.ones(600), rng.normal(size=(600, 3))))
        self.x = rng.normal(size=600) + .5*self.base[:, 1]
        self.y = rng.normal(size=600) + .2*self.x + self.base[:, 2]

    def test_against_full_sandwich(self):
        weeks = np.arange(600)//5
        weeks[300:] += 3
        model = fit(self.base, self.x, self.y, weeks)
        z = np.column_stack((self.base, self.x))
        bread = np.linalg.inv(z.T @ z)
        coef = bread @ z.T @ self.y
        self.assertAlmostEqual(model["slope"], coef[-1])
        monthly = np.zeros((weeks.max()+1, z.shape[1]))
        np.add.at(monthly, weeks, z * (self.y - z @ coef)[:, None])
        for lag in (4, 8):
            w = np.arange(len(monthly))
            kernel = np.maximum(1 - abs(w[:, None]-w)/(lag+1), 0)
            cov = bread @ monthly.T @ kernel @ monthly @ bread * 600/595
            self.assertAlmostEqual(model[f"se_{lag}w"], np.sqrt(cov[-1, -1]))

    def test_training_is_expanding(self):
        years = np.repeat([2016, 2017, 2018], 200)
        a = forecasts(self.base, self.x, self.y, years)
        self.y[400:] *= -5
        b = forecasts(self.base, self.x, self.y, years)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1]["trained_slope"], b[1]["trained_slope"])
        self.assertEqual([f["training"] for f in a], [200, 400])

    def test_decisions(self):
        r = pd.DataFrame(dict(test_id=list("abcdefg"), gain_pct=[8, 7, 6, 5, 4, 3, 2],
                              status="tested", p_4w=.01, folds=3, same_sign=[1]+[2]*6,
                              symbol=list("ABBDEFG")))
        x = pd.DataFrame(np.random.default_rng(2).random((150, 7)), columns=r.test_id)
        x["d"] = 1 - x.b
        p = x.rename_axis("day").reset_index().melt("day", value_name="percentile")
        self.assertEqual(screen(r, p).tolist(), ["unstable", "provisional", "same_symbol",
                                                 "redundant_or_low_overlap", "provisional",
                                                 "provisional", "cap"])

    def test_calibrated_is_more_conservative(self):
        model = fit(self.base, self.x, self.y, np.arange(600)//5)
        for lag in (4, 8):
            self.assertGreater(model[f"p_{lag}w"], model[f"p_{lag}w_normal"])
        half = (model["hi"] - model["lo"]) / 2
        self.assertAlmostEqual(half, critical(.05, model["weeks"], 4) * model["se_4w"])
        self.assertGreater(half, 1.96 * model["se_4w"])

    def test_simulation_is_seeded(self):
        a = simulate(100, reps=50)
        pd.testing.assert_frame_equal(a, simulate(100, reps=50))
        self.assertTrue(a.first_of_three.le(a.single).all())


class CalibrationTests(unittest.TestCase):
    def test_student_tail_closed_forms(self):
        for t in (.3, 1, 2.5, 10, 300):
            self.assertAlmostEqual(student_p(t, 1), 1 - 2/pi*atan(t), places=12)
            self.assertAlmostEqual(student_p(t, 2), 1 - t/sqrt(2 + t*t), places=12)
        for t in (1.96, 3.8, 5):
            self.assertAlmostEqual(student_p(t, 1e8) / erfc(t/sqrt(2)), 1, places=5)

    def test_fixed_b_reference(self):
        # Kiefer and Vogelsang (2005) Bartlett 97.5% polynomial in b = (lags + 1) / weeks.
        for weeks, lags in [(100, 4), (150, 4), (320, 4), (156, 8), (157, 4), (157, 8)]:
            b = (lags + 1) / weeks
            published = 1.96 + 2.9694*b + .4160*b*b - .5324*b**3
            self.assertAlmostEqual(critical(.05, weeks, lags), published, delta=.01)
            self.assertAlmostEqual(pvalue(critical(.01, weeks, lags), weeks, lags), .01, places=9)
        mean, df = fixed_b(10**7, 4)
        self.assertAlmostEqual(mean, 1, places=5)
        self.assertGreater(df, 10**6)

    def test_placebo_breaks_alignment(self):
        rng = np.random.default_rng(5)
        days = pd.bdate_range("2012-01-02", periods=400, tz="UTC")
        rows = []
        for name in ("v2/GLBX.MDP3/AA.v.0/log_return/1", "v2/GLBX.MDP3/BB.v.0/body/1"):
            pct = rng.random(len(days))
            frame = pd.DataFrame(dict(test_id=name, day=days, percentile=pct,
                                      target=4*(pct - .5) + rng.normal(size=len(days)),
                                      constant=1., last=rng.normal(size=len(days)),
                                      five=rng.normal(size=len(days)), range=rng.random(len(days)),
                                      body=rng.uniform(-1, 1, len(days)), log_scale=rng.normal(size=len(days))))
            for i, column in enumerate(BASE[1:5], 1):
                frame[column] = (days.day_of_week == i).astype(float)
            rows.append(frame)
        pairs = pd.concat(rows, ignore_index=True)
        tests = pd.DataFrame(dict(test_id=pairs.test_id.unique(), source="futures"))
        trials = placebo(tests, pairs, shifts=4)
        self.assertEqual(len(trials), 8)
        self.assertTrue(trials.calibrated_4.gt(.001).all())
        table = pd.DataFrame(summarize(trials))
        self.assertEqual(len(table), 8)
        self.assertTrue(table.calibrated.le(table.normal).all())


class DirectionTests(unittest.TestCase):
    def test_decisions(self):
        rng = np.random.default_rng(11)
        days = pd.bdate_range("2014-01-01", "2019-12-31", tz="UTC")
        frames = []
        for name, late in (("keep", .5), ("flip", -.5), ("thin", .5)):
            pct = rng.random(len(days))
            frame = pd.DataFrame(dict(test_id=name, day=days, percentile=pct,
                                      target=np.where(days.year >= 2018, late, .5) * (pct - .5) * sqrt(12)
                                      + rng.normal(size=len(days)), constant=1.,
                                      last=rng.normal(size=len(days)), five=rng.normal(size=len(days)),
                                      range=rng.random(len(days)), body=rng.uniform(-1, 1, len(days)),
                                      log_scale=rng.normal(size=len(days))))
            for i, column in enumerate(BASE[1:5], 1):
                frame[column] = (days.day_of_week == i).astype(float)
            if name == "thin":
                frame = frame[frame.day.dt.year.lt(2018) | (frame.index % 5 == 0)]
            frames.append(frame)
        pairs = pd.concat(frames, ignore_index=True)
        leads = pd.DataFrame(dict(test_id=["keep", "flip", "thin"], slope=.4))
        start, end = pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="UTC")
        table, years = check(leads, pairs, start, end)
        self.assertEqual(table.decision.tolist(), ["survives", "sign_flip", "insufficient_support"])
        self.assertEqual(sorted(years.year.unique()), [2018, 2019])
        self.assertTrue(years.training.ge(1000).all())

    def test_later_stages_stay_closed(self):
        with self.assertRaises(ValueError):
            build(Path("."), [], STOP + pd.Timedelta(days=1))
