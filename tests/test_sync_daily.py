import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from sync_daily import (
    DAY, KEY, LAGS, OHLCV, SUMMARY, TARGET, align, available_at,
    build_calendar, latest, predictors, snapshot,
)


def sample():
    rows = []
    for feed, symbol, name in [
        ("GLBX.MDP3", TARGET, "futures"),
        ("XNAS.ITCH", "QQQ", "etfs"),
        (SUMMARY, "QQQ", "etfs_summary"),
    ]:
        for t in pd.date_range("2024-07-01", "2024-07-15", tz="UTC"):
            if symbol == "QQQ" and (t.day_of_week >= 5 or t.day == 4):
                continue
            if t.day == 6 or (symbol == TARGET and t.day == 9):
                continue
            rows.append(dict(
                dataset=feed, symbol=symbol, source_file=name, ts_event=t,
                contract_changed=t.day == 8 and symbol == TARGET,
                bar_valid=t.day != 12, condition="degraded" if t.day == 11 else "available",
            ))
    return pd.DataFrame(rows)


class CalendarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = sample()
        cls.grid, cls.target = build_calendar(cls.bars)
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name) / "sync"
        cls.folder.mkdir()
        cls.grid.to_parquet(cls.folder / "source_calendar.parquet", index=False)
        for lag in LAGS:
            align(cls.grid, cls.target, lag).to_parquet(cls.folder / f"lag{lag}.parquet", index=False)
        for name, g in cls.bars.groupby("source_file"):
            synthetic = g[KEY + ["ts_event"]].copy()
            for col in OHLCV:
                synthetic[col] = g.ts_event.dt.day
            synthetic.to_parquet(cls.folder.parent / f"{name}.parquet", index=False)

    def test_summary_dst_and_delay(self):
        dates = pd.to_datetime(["2024-01-03", "2024-07-03"], utc=True)
        ready = available_at(dates, SUMMARY, pd.Timedelta(hours=1))
        self.assertEqual(list(ready.strftime("%d %H:%M")), ["04 02:15", "04 01:15"])
        with self.assertRaises(ValueError):
            available_at(dates, SUMMARY, -DAY)

    def test_calendar_retains_missing_and_special_dates(self):
        indexed = self.target.set_index("cutoff")
        self.assertEqual(len(indexed), 15)
        self.assertEqual(indexed.loc["2024-07-09", "target_status"], "missing")
        self.assertEqual(indexed.loc["2024-07-04", "target_type"], "shortened")
        self.assertEqual(indexed.loc["2024-07-07", "target_type"], "weekend")
        self.assertFalse(indexed.loc["2024-07-08", "primary_target"])
        self.assertTrue(indexed.loc["2024-07-10", "primary_target"])

    def test_lag1_even_exact_boundary_is_too_late(self):
        grid = self.grid.assign(available_at=self.grid.source_day + DAY)
        pairs = align(grid, self.target, 1)
        self.assertTrue(pairs.source_status.eq("pending").all())
        self.assertFalse(pairs.eligible_pair.any())
        self.assertTrue(predictors(date(2024, 7, 10), 1, folder=self.folder).empty)

    def test_weekend_is_separate_and_stale_values_are_not_reused(self):
        day = date(2024, 7, 9)
        self.assertTrue(predictors(day, folder=self.folder).empty)
        sunday = predictors(day, source_type="weekend", folder=self.folder)
        self.assertEqual(sunday.symbol.tolist(), [TARGET])
        self.assertEqual(sunday.open.tolist(), [7])
        ages = latest(day, self.folder)
        self.assertEqual(ages.loc[ages.symbol.eq("QQQ"), "age_days"].tolist(), [4, 4])
        self.assertTrue(latest(date(2024, 7, 1), self.folder).status.eq("no_history").all())

    def test_no_outcome_leakage_and_feed_identity(self):
        # The target is degraded. The exact-day sources must be independent of that.
        day = date(2024, 7, 11)
        view = predictors(day, folder=self.folder)
        self.assertEqual(set(view.dataset), {"XNAS.ITCH", SUMMARY})
        self.assertEqual(view.close.tolist(), [9, 9])
        self.assertNotIn("target_status", view)
        self.assertTrue(view.available_at.lt(pd.Timestamp(day, tz="UTC")).all())
        pairs = align(self.grid, self.target, 2)
        self.assertFalse(pairs.loc[pairs.cutoff.dt.day.eq(11), "eligible_pair"].any())
        self.assertEqual(len(pairs), 15 * 3)

    def test_invalid_degraded_and_switched_predictors(self):
        for day, expected in [(10, "switch"), (13, "quality"), (14, "invalid")]:
            view = snapshot(date(2024, 7, day), 2, self.folder)
            self.assertEqual(view.loc[view.symbol.eq(TARGET), "source_status"].item(), expected)
        # A later Friday report must not silently skip a flagged Thursday.
        self.assertTrue(latest(date(2024, 7, 13), self.folder).status.eq("quality").all())

    def test_input_guards(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_calendar(pd.concat([self.bars, self.bars]))
        with self.assertRaisesRegex(ValueError, "midnight"):
            build_calendar(self.bars.assign(ts_event=self.bars.ts_event + pd.Timedelta(hours=1)))
        with self.assertRaisesRegex(ValueError, "outside"):
            snapshot(date(2020, 1, 1), 2, self.folder)
        with self.assertRaisesRegex(ValueError, "lag"):
            align(self.grid, self.target, 0)
