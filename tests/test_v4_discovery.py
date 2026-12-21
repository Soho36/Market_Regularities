"""Synthetic-only tests of the design, publication guard and V4 reporting workflow."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_v4 as run
import v4_power as power


class DiscoveryTests(unittest.TestCase):
    def test_design_selection_and_tie(self):
        table = pd.read_csv(run.HERE / run.POWER, keep_default_na=False)
        self.assertEqual(power.select(table), 30)
        table.loc[(table.horizon == 60) & (table.scenario == "half"), "detect_rate"] = .615
        self.assertEqual(power.select(table), 60)
        table.loc[(table.horizon == 60) & (table.scenario == "minimum"), "detect_rate"] = .79
        self.assertEqual(power.select(table), 30)
        table.loc[table.scenario == "null", "detect_rate"] = .066
        with self.assertRaisesRegex(ValueError, "No eligible"):
            power.select(table)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            power.select(table.iloc[1:])

    def test_simulation_seed_and_scenarios(self):
        first = list(power.measure(30, reps=3, draws=15))
        self.assertEqual(first, list(power.measure(30, reps=3, draws=15)))
        self.assertEqual([x["scenario"] for x in first], list(power.SCENARIOS))
        self.assertGreater(first[-1]["mean_gain_pct"], first[0]["mean_gain_pct"])

    def test_lock_checks_inputs_before_use(self):
        archived = (run.HERE / run.LOCK).read_bytes()
        lock = json.loads(archived)
        self.assertEqual(lock["files"], run.source_hashes())
        with self.assertRaisesRegex(ValueError, "full published"):
            run.verify(Path("irrelevant"), "master")
        with patch.object(run.subprocess, "check_output", return_value=archived), \
                patch.object(run, "identity", return_value=lock["audit"]) as hashes:
            self.assertEqual(run.verify(Path("fake"), "1"*40), lock)
            hashes.return_value = {}
            with self.assertRaisesRegex(ValueError, "archive"):
                run.verify(Path("fake"), "1"*40)
            with patch.object(run, "source_hashes", return_value={}):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    run.verify(Path("fake"), "1"*40)

    def test_synthetic_matched_run_and_replay(self):
        days = pd.bdate_range("2010-06-07", "2018-12-31", tz="UTC").repeat(12)
        slots = np.arange(len(days)) % 12
        local = days.tz_localize(None) + pd.to_timedelta(600 + 30*slots, unit="min")
        cutoff = local.tz_localize("America/New_York").tz_convert("UTC")
        rng = np.random.default_rng(411)
        frame = pd.DataFrame(dict(day=days, slot=slots, cutoff=cutoff,
                                  end=cutoff+pd.Timedelta(minutes=30),
                                  available_at=cutoff-pd.Timedelta(minutes=5),
                                  y=rng.integers(2, size=len(days)), threshold_ticks=24, floor_bound=0.))
        for name in run.NQ_FEATURES + run.EXTRA_FEATURES:
            frame[name] = rng.standard_normal(len(days))
        frame.loc[len(days)-1, run.EXTRA_FEATURES[0]] = np.nan
        with TemporaryDirectory() as tmp, patch.object(run, "ROOT", Path(tmp)), \
                patch.object(run, "build", side_effect=lambda *args: frame.copy()), \
                patch.object(run, "verify", return_value={}), patch.object(run, "load_audit"), \
                patch("builtins.print"):
            output = run.run(Path("fake"), "f"*40)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["rows"], int((days.year >= 2012).sum())-1)
            self.assertEqual(summary["protocol_commit"], "f"*40)
            self.assertEqual(run.render(output).count("<td>Null</td>"), 3)
            self.assertEqual(run.run(Path("fake"), "f"*40), output)
            (output / "summary.json").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "archive changed"):
                run.run(Path("fake"), "f"*40)


if __name__ == "__main__":
    unittest.main()
