"""Exercise the frozen input checks with synthetic files and no price data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import run_v3 as d


class LockTests(unittest.TestCase):
    def test_analysis_is_pinned(self):
        lock = json.loads((d.HERE / d.LOCK).read_text(encoding="utf-8"))["inputs"]
        self.assertEqual(lock["files"], d.identity(d.HERE, d.ANALYSIS))
        self.assertEqual((lock["horizon"], lock["tests"]), (5, 18))

    def test_reject_changed_data_and_rewritten_manifest(self):
        with TemporaryDirectory() as folder, patch.object(d, "HERE", Path(folder)):
            audit, power = d.HERE / "audit", d.HERE / "power"
            audit.mkdir()
            power.mkdir()
            for name in d.ANALYSIS:
                (d.HERE / name).write_bytes(b"synthetic")
            for name in d.AUDIT:
                (audit / name).write_bytes(b"synthetic")
            rows = []
            for h in [5, 15, 30, 60]:
                (power / f"calendar_{h}.parquet").write_bytes(b"synthetic")
                for effect in (0, .02):
                    rows.append(dict(horizon=h, effect=effect, family=1, joint=1/h, lag4=.05, lag8=.05))
            pd.DataFrame(rows).to_csv(power / "power.csv", index=False)
            manifest = dict(stage="power", horizon=5, code=d.identity(d.HERE, d.CODE),
                            audit=d.identity(audit, d.AUDIT),
                            files=d.identity(power, [p.name for p in power.iterdir()]))
            receipt = power / "manifest.json"
            receipt.write_text(json.dumps(manifest), encoding="utf-8")
            lock = dict(inputs=d.inputs(audit, power))
            (d.HERE / d.LOCK).write_text(json.dumps(lock), encoding="utf-8")
            self.assertEqual(d.verify(audit, power), lock)
            for path in [audit / "minutes.parquet", power / "calendar_5.parquet",
                         power / "calendar_60.parquet", power / "power.csv", d.HERE / d.PROTOCOL]:
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    d.verify(audit, power)
                path.write_bytes(original)
            (power / "calendar_5.parquet").write_bytes(b"changed")
            manifest["files"] = d.identity(power, manifest["files"])
            receipt.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lock mismatch"):
                d.verify(audit, power)


if __name__ == "__main__":
    unittest.main()
