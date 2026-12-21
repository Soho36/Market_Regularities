"""V4 probability forecasts using only generated observations."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from v4_models import forecast, predict


class LogisticTests(unittest.TestCase):
    def test_population_scaling_penalty_and_unpenalized_intercept(self):
        rng = np.random.default_rng(108)
        x = rng.normal(size=(127, 3)) * [1, 4, .001] + [4, -10, .02]
        z = (x - x.mean(0)) / x.std(0)
        y = (rng.normal(size=len(x)) < -.7 + z[:, 1] + .1*z[:, 2]).astype(float)
        # Probe the fitted logit at the mean and one population SD above in each dimension.
        probes = np.vstack((x.mean(0), x.mean(0) + np.diag(x.std(0))))
        p = predict(x, y, probes)
        logits = np.log(p / (1 - p))
        coef = logits[1:] - logits[0]
        fitted = 1 / (1 + np.exp(-logits[0] - z @ coef))
        self.assertAlmostEqual(fitted.mean(), y.mean(), places=9)
        np.testing.assert_allclose(z.T @ (fitted-y) / len(x), -.001 * coef, atol=1.1e-10)
        # Holding a forecast fixed while changing other evaluation rows must preserve it.
        alone = predict(x, y, np.vstack((probes[0], np.ones(3)*1e7)))
        self.assertAlmostEqual(alone[0], p[0], places=12)

    def test_constants_collinearity_separation_and_extreme_predictions(self):
        y = np.arange(100) % 4 == 0
        x = np.full((len(y), 1), .1)
        np.testing.assert_allclose(predict(x, y, [[.1], [1e6]]), [.25, .25])
        x = np.column_stack((x, y, y, ~y))
        with np.errstate(over="raise"):
            p = predict(x, y, [[.1, 1e5, 1e5, 0], [.1, 0, 0, 1e5]])
        np.testing.assert_allclose(p, [1., 0.])

    def test_invalid_inputs_and_solver_failure(self):
        for x, y, test in [([[1], [2]], [1, 1], [[1]]), ([[1], [2]], [1, .9], [[1]]),
                           ([[1], [np.nan]], [0, 1], [[1]]), ([[1], [2]], [1, 0], [[np.inf]]),
                           ([[1], [2]], [1, 0], [[1, 2]]), ([[1]], [1, 0], [[1]])]:
            with self.assertRaises(ValueError):
                predict(x, y, test)
        with patch("v4_models.MAX_ITER", 1), self.assertRaises(ArithmeticError):
            predict([[1], [2]], [1, 0], [[2]])


def observations():
    first = pd.bdate_range("2010-06-07", periods=100, tz="UTC")
    days = first.append([pd.bdate_range(f"{year}-01-01", periods=100 if year == 2011 else 150,
                                       tz="UTC") for year in range(2011, 2019)])
    rng = np.random.default_rng(20)
    slot = np.tile(np.arange(6), len(days))
    nq, es, noise = rng.normal(size=(3, len(slot)))
    y = (noise < nq + .5*es - .1*slot).astype(int)
    return pd.DataFrame(dict(day=days.repeat(6), slot=slot, nq=nq, es=es, y=y))


class FoldTests(unittest.TestCase):
    def test_annual_models_and_slot_climatology_use_identical_prior_rows(self):
        data = observations()
        out = forecast(data, 60, ["nq"], ["es"])
        self.assertEqual(len(out), 7 * 150 * 6)
        self.assertEqual(out.day.dt.year.unique().tolist(), list(range(2012, 2019)))
        self.assertTrue(out[data.columns].equals(data.loc[out.index]))
        for year in range(2012, 2019):
            fold = out[out.day.dt.year == year]
            train = data[data.day.dt.year < year]
            self.assertTrue(fold.train_rows.eq(len(train)).all())
            self.assertTrue(fold.train_days.eq(train.day.nunique()).all())
            np.testing.assert_allclose(fold.p_climate, fold.slot.map(train.groupby("slot").y.mean()))
        # Reconstruct the last fold with both full indicator sets.
        for fields, name in [(["nq"], "p_nq"), (["nq", "es"], "p_joint")]:
            x = np.column_stack((pd.get_dummies(data.slot), pd.get_dummies(data.day.dt.day_of_week),
                                 data[fields]))
            expected = predict(x[:len(train)], train.y, x[len(train):])
            np.testing.assert_allclose(fold[name], expected, atol=1e-12)

    def test_future_perturbation_and_same_year_label_independence(self):
        data = observations()
        out = forecast(data, 60, ["nq"], ["es"])
        last = data.day.dt.year.eq(2018)
        data.loc[last, "y"] = 1 - data.loc[last, "y"]
        data.loc[last, "es"] *= -4
        changed = forecast(data, 60, ["nq"], ["es"])
        prior = out.day.dt.year < 2018
        pd.testing.assert_frame_equal(out.loc[prior], changed.loc[prior])
        pd.testing.assert_frame_equal(out[["p_nq", "p_climate"]], changed[["p_nq", "p_climate"]])
        self.assertFalse(out.p_joint.equals(changed.p_joint))

    def test_enforce_day_and_per_slot_minima_and_training_classes(self):
        data = observations()
        train = data.day.dt.year < 2012
        test = data.day.dt.year == 2012
        for period in (train, test):
            with self.assertRaises(ValueError):
                forecast(data.drop(data[period].index[:6]), 60, ["nq"], ["es"])
            slot = data.index[period & data.slot.eq(0)]
            with self.assertRaises(ValueError):
                forecast(data.drop(slot[19:]), 60, ["nq"], ["es"])
            self.assertTrue(len(forecast(data.drop(slot[20:]), 60, ["nq"], ["es"])) > 0)
        data.loc[train, "y"] = 0
        with self.assertRaises(ValueError):
            forecast(data, 60, ["nq"], ["es"])

    def test_invalid_dates_order_slots_and_features(self):
        data = observations()
        for index, field, value in [(0, "day", pd.Timestamp("2010-06-04", tz="UTC")),
                                    (-1, "day", pd.Timestamp("2019-01-01", tz="UTC")),
                                    (0, "day", pd.NaT), (1, "slot", 0), (1, "slot", -1),
                                    (-1, "slot", 6), (0, "es", np.nan), (-1, "y", -1)]:
            broken = data.copy()
            broken.iloc[index, broken.columns.get_loc(field)] = value
            with self.assertRaises(ValueError):
                forecast(broken, 60, ["nq"], ["es"])
        with self.assertRaises(ValueError):
            forecast(data.iloc[::-1], 60, ["nq"], ["es"])
        with self.assertRaises(ValueError):
            forecast(data, 60, ["y"], ["es"])


if __name__ == "__main__":
    unittest.main()
