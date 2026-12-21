"""V3 discovery checks built entirely from synthetic observations."""

import unittest

import numpy as np
import pandas as pd

from run_v3 import decide, evaluate, forecasts, inference
from v2_stats import fit
from v3_design import CONTROLS, MENU, weeks


def sessions(*counts):
    return pd.DatetimeIndex(np.concatenate([
        pd.bdate_range(f"{2014+i}-01-01", periods=n).to_numpy() for i, n in enumerate(counts)
    ]), tz="UTC")


def panel(*counts):
    """Four time slots per session with a correlated predictor and daily noise."""
    days = pd.Series(sessions(*counts).repeat(4))
    rng = np.random.default_rng(4332)
    base = np.column_stack((np.tile(np.eye(4), (sum(counts), 1)), rng.normal(size=len(days))))
    x = 1.7 * base[:, -1] + np.repeat(rng.normal(size=sum(counts)), 4) + rng.normal(size=len(days))
    y = 2 * base[:, -1] - .12 * x + np.repeat(rng.normal(size=sum(counts)), 4) + rng.normal(size=len(days))
    return base, x, y, days


class ForecastTests(unittest.TestCase):
    def test_require_distinct_training_and_evaluation_days(self):
        self.assertEqual(forecasts(*panel(199, 30)), [])
        self.assertEqual(forecasts(*panel(200, 29)), [])
        base, x, y, days = panel(200, 30)
        x[:800] = base[:800, -1]
        self.assertEqual(forecasts(base, x, y, days), [])

    def test_singular_evaluation_keeps_forecasts_but_has_no_yearly_slope(self):
        base, x, y, days = panel(200, 30)
        x[800:] = base[800:, -1]
        fold, = forecasts(base, x, y, days)
        self.assertTrue(np.isnan(fold["annual_slope"]))
        self.assertTrue(np.isfinite(fold["gain_pct"]))

    def test_expanding_matched_fits_and_future_perturbation(self):
        base, x, y, days = panel(200, 30, 29, 40)
        folds = forecasts(base, x, y, days)
        self.assertEqual([f["year"] for f in folds], [2015, 2017])
        self.assertEqual([f["training_days"] for f in folds], [200, 259])
        self.assertEqual([f["evaluated_days"] for f in folds], [30, 40])
        z = np.column_stack((base, x))
        for fold in folds:
            train = days.dt.year.to_numpy() < fold["year"]
            test = days.dt.year.to_numpy() == fold["year"]
            self.assertEqual(fold["training"], train.sum())
            self.assertEqual(fold["evaluated"], test.sum())
            for name, design in (("baseline", base), ("extended", z)):
                beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
                sse = np.sum((y[test] - design[test] @ beta)**2)
                self.assertAlmostEqual(fold[name + "_sse"], sse)
            self.assertAlmostEqual(fold["trained_slope"], beta[-1])
            self.assertAlmostEqual(fold["annual_slope"], np.linalg.lstsq(z[test], y[test], rcond=None)[0][-1])
            self.assertAlmostEqual(fold["gain_pct"], 100 * (1 - fold["extended_sse"] / fold["baseline_sse"]))
        y[days.dt.year == 2017] *= -9
        changed = forecasts(base, x, y, days)
        self.assertEqual(folds[0], changed[0])
        self.assertEqual(folds[1]["trained_slope"], changed[1]["trained_slope"])
        self.assertNotEqual(folds[1]["annual_slope"], changed[1]["annual_slope"])


class InferenceTests(unittest.TestCase):
    def test_partial_effect_and_calendar_week_uncertainty(self):
        base, x, y, days = panel(200, 180, 90)
        week = weeks(days)
        self.assertGreater(np.diff(week).max(), 8)
        out = inference(base, x, y, week)
        z = np.column_stack((base, x))
        beta = np.linalg.lstsq(z, y, rcond=None)[0]
        slope = beta[-1]
        rx = x - base @ np.linalg.lstsq(base, x, rcond=None)[0]
        self.assertAlmostEqual(out["slope"], slope)
        self.assertAlmostEqual(out["sd_unique"], rx.std())
        self.assertAlmostEqual(out["effect"], slope * rx.std())
        reference = fit(base, x, y, week)
        for name in ("se_4w", "p_4w", "se_8w", "p_8w", "lo", "hi"):
            self.assertAlmostEqual(out[name], reference[name], places=11)
        # Draw actual week indices, including empty weeks and the final partial block.
        score = np.bincount(week, weights=rx * (y - z @ beta)) / (rx @ rx)
        score -= score.mean()
        n = len(score)
        starts = np.random.default_rng(310841).integers(n, size=(9999, (n + 3) // 4))
        idx = ((starts[:, :, None] + np.arange(4)) % n).reshape(9999, -1)[:, :n]
        ci = np.quantile(slope + score[idx].sum(axis=1), [.025, .975])
        np.testing.assert_allclose([out["boot_lo"], out["boot_hi"]], ci, atol=1e-10)

    def test_reject_collinearity(self):
        base, x, y, days = panel(200, 50)
        for design, predictor in [(base, base[:, 0]), (np.column_stack((base, base[:, 0])), x)]:
            with self.assertRaises(ValueError):
                inference(design, predictor, y, weeks(days))


class DecisionTests(unittest.TestCase):
    def test_incomplete_or_reordered_registry_is_rejected(self):
        table = pd.DataFrame(MENU, columns=["symbol", "feature"])
        for invalid in [table.iloc[:-1], table.iloc[::-1]]:
            with self.assertRaises(ValueError):
                decide(invalid)

    def test_both_lags_and_full_holm_family(self):
        table = pd.DataFrame(MENU, columns=["symbol", "feature"]).assign(
            status="unsupported", p_4w=np.nan, p_8w=np.nan, folds=0, agree=0, gain_pct=np.nan)
        table.loc[:1, ["status", "p_4w", "p_8w"]] = [["ok", .001, .002], ["ok", .002, .003]]
        result = decide(table)
        np.testing.assert_allclose(result.holm_4w, [.018, .034] + [1.] * 16)
        np.testing.assert_allclose(result.holm_8w, [.036, .051] + [1.] * 16)
        self.assertEqual(result.corrected.tolist(), [True] + [False] * 17)
        self.assertFalse(result.screen.any())
        self.assertFalse(result.lead.any())

    def test_screen_requires_stability_and_gain_before_ranking_within_market(self):
        table = pd.DataFrame(MENU, columns=["symbol", "feature"]).assign(
            status="ok", p_4w=.05, p_8w=.05, folds=3, agree=2, gain_pct=.1)
        table.loc[0, "gain_pct"] = .2
        table.loc[1, ["gain_pct", "p_8w"]] = [.5, .051]
        table.loc[2, ["gain_pct", "p_4w"]] = [.5, .051]
        table.loc[3, ["gain_pct", "folds", "agree"]] = [.5, 1, 1]
        table.loc[4, ["gain_pct", "folds"]] = [.5, 4]
        table.loc[6:7, "gain_pct"] = .4  # Exact tie goes to the first feature in the registry.
        table.loc[12:, "gain_pct"] = 0.
        result = decide(table)
        self.assertFalse(result.corrected.any())
        self.assertEqual(result.index[result.screen].tolist(), [0, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(result.index[result.lead].tolist(), [0, 6])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        days = sessions(200, 30, 30)
        n = len(days) * 72
        rng = np.random.default_rng(1347)
        frame = pd.DataFrame(rng.uniform(-.5, .5, (n, len(CONTROLS))) * np.sqrt(12), columns=CONTROLS)
        frame["day"] = days.repeat(72)
        frame["slot"] = np.arange(n) % 72
        frame["scale"] = np.exp(rng.normal(size=n))
        frame["ES_ret"] = rng.uniform(-.5, .5, n) * np.sqrt(12)
        distance = abs(frame.ES_ret - frame.NQ_ret) / np.sqrt(12)
        # Unequal annual noise makes a simple mean of annual percentage gains inappropriate.
        noise = np.where(frame.day.dt.year.eq(2016), .6, .1)
        frame["y"] = .7 * frame.NQ_ret + 2.5 * distance + rng.normal(size=n) * noise
        self.frame = frame

    def test_coverage_counts_unique_sessions_weekdays_and_slots(self):
        frame = self.frame
        days = sessions(200, 140)
        keep = (days.day_of_week != 0) | (np.cumsum(days.day_of_week == 0) <= 24)
        cases = [frame.iloc[:249*72], frame[(frame.slot > 0) | (frame.index < 99*72)],
                 frame.assign(day=days[keep][:260].repeat(72))]
        for subset in cases:
            row, folds = evaluate(subset, "ES", "ret")
            self.assertEqual(row["status"], "coverage")
            self.assertTrue(np.isnan(row["p_4w"]))
            self.assertEqual(folds, [])

    def test_disagreement_and_pooled_forecast_gain_on_matching_rows(self):
        frame = self.frame
        frame.loc[0, "NQ_volume"] = np.nan
        frame.loc[72, "ES_ret"] = np.nan
        frame.loc[144, "scale"] = 0.
        row, folds = evaluate(frame, "ES", "disagreement")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["rows"], len(frame) - 3)
        self.assertEqual(row["days"], 260)
        self.assertEqual(row["min_slot"], 257)
        self.assertAlmostEqual(row["slope"], 2.5, delta=.04)
        self.assertEqual(row["folds"], 2)
        self.assertEqual(row["agree"], 2)
        self.assertEqual(folds[0]["training"], 200 * 72 - 3)
        reference = sum(f["baseline_sse"] for f in folds)
        extended = sum(f["extended_sse"] for f in folds)
        self.assertAlmostEqual(row["gain_pct"], 100 * (1 - extended / reference))


if __name__ == "__main__":
    unittest.main()
