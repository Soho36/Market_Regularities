import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from feature_plan import PLAN, calendar_ready, enumerate_plan, read_toml, support


def calendar(start, days):
    dates = pd.date_range(start, periods=days, tz="UTC")
    return pd.DataFrame(dict(
        dataset="GLBX.MDP3", symbol="HG.v.0", source_day=dates,
        available_at=dates + pd.Timedelta(hours=25), contract_changed=False,
        status="ok", day_type=["weekend" if d.day_of_week >= 5 else "regular" for d in dates],
    ))


class FeaturePlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = read_toml(PLAN)
        self.tests = enumerate_plan(self.plan)

    def test_fixed_family_and_scope(self):
        self.assertEqual(self.tests.test_id.nunique(), 457)
        self.assertEqual(self.tests.groupby("source").size().to_dict(),
                         {"futures": 340, "bitcoin": 17, "etfs": 100})
        self.assertEqual(set(self.tests.lag_days), {2})
        self.assertEqual(set(self.tests[self.tests.source == "etfs"].required_bars), {1})
        r = self.tests[self.tests.feature == "log_return"]
        self.assertTrue(r.required_bars.eq(r.window + 1).all())
        self.plan["features"]["body"]["windows"].append(1)
        with self.assertRaises(ValueError):
            enumerate_plan(self.plan)

    def test_warmup_excludes_current_and_expires(self):
        g = calendar("2020-01-06", 8)
        g.loc[[3, 4], "status"] = "missing"
        # Wednesday has two past values. Next Monday has only Wednesday left.
        ready = calendar_ready(g, bars=1, history=2, limit=3)
        self.assertEqual(ready.tolist(), [g.source_day.iloc[2]])

    def test_missing_regular_position_breaks_window(self):
        g = calendar("2020-01-06", 5)
        g.loc[2, "status"] = "quality"
        ready = calendar_ready(g, bars=2, history=1, limit=5)
        self.assertEqual(ready.tolist(), [g.source_day.iloc[4]])

    def test_sunday_roll_cannot_be_hidden_by_weekday_filter(self):
        g = calendar("2020-01-09", 6)
        g.loc[3, "contract_changed"] = True
        ready = calendar_ready(g, bars=2, history=1, limit=5)
        self.assertEqual(ready.tolist(), [g.source_day.iloc[5]])
        g.loc[3, "contract_changed"] = False
        self.assertEqual(len(calendar_ready(g, 2, 1, 5)), 2)

    def test_cutoff_split_and_holdout(self):
        plan = dict(self.plan, history_values=1, history_limit=2)
        test = self.tests.query("symbol == 'HG.v.0' and feature == 'body'")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            g = calendar("2024-12-23", 15)
            pairs = g[["dataset", "symbol", "source_day", "available_at"]].copy()
            pairs["cutoff"] = pairs.source_day + pd.Timedelta(days=2)
            pairs["primary_pair"] = g.day_type.eq("regular") & pairs.cutoff.dt.day_of_week.lt(5)
            # Duplicate a forbidden-period row. Filters must exclude it before validation.
            pd.concat([g, g.tail(1)]).to_parquet(folder / "source_calendar.parquet", index=False)
            pd.concat([pairs, pairs.tail(1)]).to_parquet(folder / "lag2.parquet", index=False)
            report = support(test, plan, folder)
            self.assertEqual(report.confirmation.item(), 2)  # Dec 26 and 27
            self.assertFalse(report.calendar_possible.item())
            with self.assertRaisesRegex(ValueError, "timing"):
                support(test, dict(plan, buffer_hours=0), folder)
