import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from calibration_v2 import calendar_rates, calendar_trials, week_matches
from run_v2 import design
from v2_calendar import BASE, ENDS


class CalendarPlaceboTests(unittest.TestCase):
    def test_exact_week_matching_across_missing_dates_and_year_end(self):
        days = pd.to_datetime(["2017-12-25", "2017-12-26", "2018-01-02", "2018-01-08"], utc=True)
        i, j = week_matches(days, 1)
        np.testing.assert_array_equal(i, [1])
        np.testing.assert_array_equal(j, [2])
        self.assertEqual(len(week_matches(days, 3)[0]), 0)
        for offset in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                week_matches(days, offset)
        for dates in (days[::-1], days.repeat(2), [ENDS["futures"]]):
            with self.assertRaises(ValueError):
                week_matches(dates, 1)

    def test_controls_move_with_outcome_and_unavailable_shifts_are_counted(self):
        days = pd.bdate_range("2014-01-06", periods=400, tz="UTC").delete([22, 38, 101])
        rng = np.random.default_rng(42)
        sample = pd.DataFrame(rng.normal(size=(len(days), len(BASE))), columns=BASE)
        sample["test_id"] = "test"
        sample["day"] = days
        sample["percentile"] = rng.random(len(days))
        sample["target"] = rng.normal(size=len(days))
        base, x, y, weeks = design(sample)
        reference = sample.index[days.isin(days + pd.Timedelta(weeks=13))]
        original = sample.index[days.isin(days - pd.Timedelta(weeks=13))]
        with patch("calibration_v2.fit") as model:
            model.return_value = {"p_4w": .04, "p_8w": .08, "p_4w_normal": .03, "p_8w_normal": .07}
            trials = calendar_trials(sample, offsets=[13, 104])
        model.assert_called_once()
        for got, want in zip(model.call_args.args,
                             [base[reference], x[original], y[reference], weeks[reference]], strict=True):
            np.testing.assert_equal(got, want)
        self.assertEqual(trials.status.tolist(), ["tested", "insufficient_support"])
        rates = calendar_rates(trials)
        self.assertEqual(rates[rates.offset_weeks.eq(13)].calibrated.sum(), 1)
        skipped = rates[rates.offset_weeks.eq(104)]
        self.assertTrue(skipped.calibrated.isna().all())
        self.assertTrue(skipped.evaluated.eq(0).all())

    def test_unavailable_offsets_do_not_count_as_negative_results(self):
        trial = pd.DataFrame([dict(offset_weeks=260, status="insufficient_support", n=120)])
        rates = calendar_rates(trial)
        self.assertTrue(rates.attempted.eq(1).all())
        self.assertTrue(rates.evaluated.eq(0).all())
        self.assertTrue(rates.normal.isna().all())
        self.assertTrue(rates.calibrated.isna().all())
