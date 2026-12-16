import unittest

import numpy as np
import pandas as pd

from nq_sessions import choose
from run_v2 import screen
from simulate_power import simulate
from v2_calendar import BASE, ENDS, align, targets
from v2_stats import fit, forecasts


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

    def test_simulation_is_seeded(self):
        a = simulate(100, reps=50)
        pd.testing.assert_frame_equal(a, simulate(100, reps=50))
        self.assertTrue(a.first_of_three.le(a.single).all())
