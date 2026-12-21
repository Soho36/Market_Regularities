import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from v2_report import direction_report, render


class DirectionReportTests(unittest.TestCase):
    start = pd.Timestamp("2019-01-01", tz="UTC")
    stop = pd.Timestamp("2022-01-01", tz="UTC")
    slot = "v2/GLBX.MDP3/HG.v.0/upper_wick/1"

    def test_sensitivity_and_concentration(self):
        table = pd.DataFrame([dict(
            test_id=self.slot, n=644, weeks=157, slope=.095211, discovery_slope=.097656,
            p_4w=.042555, p_8w=.053443, se_4w=.0448392, se_8w=.0454508,
            gain_pct=.66314, decision="survives")])
        years = pd.DataFrame(dict(test_id=self.slot, year=[2019, 2020, 2021],
                                  gain_pct=[-1., 2., 4.], baseline_sse=100.,
                                  extended_sse=[101., 98., 96.]))
        report = direction_report(table, years, self.start, self.stop)
        self.assertIn("2019-01-01 to 2021-12-31", report)
        self.assertIn("+0.0033 to +0.1871 | 0.0426", report)
        self.assertIn("-0.0015 to +0.1920 | 0.0534", report)
        self.assertIn("2021, accounting for 80.0%", report)
        self.assertIn("survives", report)

    def test_untested_slot(self):
        table = pd.DataFrame([dict(test_id=self.slot, n=50, discovery_slope=.1,
                                   decision="insufficient_support")])
        report = direction_report(table, pd.DataFrame(), self.start, self.stop)
        self.assertIn("insufficient_support", report)
        self.assertNotIn("nan", report)


class DiscoveryReportTests(unittest.TestCase):
    def test_original_and_calibrated(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        meta = dict(stage="discovery", tests=1, tested=1, digest="synthetic", nominal=1, corrected=0,
                    audit=dict(status=dict(ok=500), sessions=503, same_daily_id=499))
        (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        pd.DataFrame([dict(test_id="A", year=2018, extended_sse=99., baseline_sse=100.)]).to_csv(
            root / "forecast_years.csv", index=False)
        pd.DataFrame([dict(dates=500, slope=0., single=.05, first_of_three=.017)]).to_csv(
            root / "power.csv", index=False)
        row = dict(test_id="A", symbol="HG.v.0", feature="upper_wick", window=1,
                   same_sign=2, folds=2, gain_pct=1., decision="provisional",
                   n=500, slope=.01, p_4w=.04, holm_4w=.6, holm_8w=.7)
        pd.DataFrame([row]).to_csv(root / "results.csv", index=False)
        render(root)
        original = (root / "REPORT.html").read_text(encoding="utf-8")
        self.assertIn("original normal approximation", original)
        self.assertNotIn("calibration.csv", original)
        self.assertNotIn("remain closed", original)
        pd.DataFrame([dict(row, p_4w_normal=.03)]).to_csv(root / "results.csv", index=False)
        pd.DataFrame([dict(check="placebo", dates=500, lags=4, level=.05,
                           normal=.06, calibrated=.05, se=.003)]).to_csv(root / "calibration.csv", index=False)
        render(root)
        amended = (root / "REPORT.html").read_text(encoding="utf-8")
        self.assertIn("calibrated reference", amended)
        self.assertIn("calibration.csv", amended)
        self.assertIn("With one survivor the confirmation threshold is 5%", amended)
        self.assertIn("sensitivity checks", amended)
        self.assertNotIn("remain closed", amended)
