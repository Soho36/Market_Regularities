import unittest

import pandas as pd

from audit_daily import annotate


class AuditTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2020-01-01", periods=5, tz="UTC")
        self.conditions = {str(d.date()): "available" for d in dates}
        self.bars = pd.DataFrame(dict(
            symbol=["NQ.v.0"] * 4 + ["ES.v.0"], ts_event=dates,
            instrument_id=[1, 1, 2, 2, 2], volume=[8] * 5,
            open=[10] * 5, high=[30] * 5, low=[8] * 5, close=[10, 11, 20, 21, 21],
        ))

    def test_roll_boundary_and_first_bar(self):
        df = annotate(self.bars.iloc[::-1], self.conditions, True)
        nq = df[df.symbol == "NQ.v.0"]
        self.assertEqual(nq.contract_changed.tolist(), [False, False, True, False])
        self.assertEqual(nq.return_from_prev_bar.isna().tolist(), [True, False, True, False])
        self.assertAlmostEqual(nq.return_from_prev_bar.iloc[3], 0.05)
        self.assertTrue(df[df.symbol == "ES.v.0"].return_from_prev_bar.isna().all())

    def test_quality_on_both_sides_of_return(self):
        self.bars["instrument_id"] = 1
        self.conditions["2020-01-02"] = "degraded"
        df = annotate(self.bars, self.conditions, True)
        self.assertEqual(df.return_from_prev_bar.count(), 1)
        self.assertTrue(annotate(self.bars, {}, True).return_from_prev_bar.isna().all())

    def test_duplicate_invalid_and_fund(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            annotate(pd.concat([self.bars, self.bars]), self.conditions, True)
        self.bars.loc[1, "low"] = 12
        df = annotate(self.bars, self.conditions, False)
        self.assertEqual((~df.bar_valid).sum(), 1)
        self.assertNotIn("contract_changed", df)
        self.assertNotIn("return_from_prev_bar", df)
