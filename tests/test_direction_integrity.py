"""Reproduce the v2 integrity checks using temporary, synthetic archives only."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import direction_v2 as direction


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class DirectionIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(direction, "ROOT", self.root))
        self.folder = self.root / "discovery-new-location"
        self.folder.mkdir()
        self.bars = pd.DataFrame({
            "day": [direction.START, direction.OPEN + direction.DAY, direction.STOP - direction.DAY],
            "close": [100., 105., 101.],
        })
        self.audit = self.write_sessions()
        protocol = "Synthetic protocol\n"
        (self.folder / "RESEARCH_PROTOCOL_V2.md").write_text(protocol, encoding="utf-8")
        self.meta = dict(stage="discovery", audit=self.audit, provisional=list(direction.LEADS),
                         protocol_sha256=digest(protocol))
        (self.folder / "manifest.json").write_text(json.dumps(self.meta), encoding="utf-8")
        self.results = pd.DataFrame([
            dict(test_id=name, source="futures", slope=.1 * sign, decision="provisional")
            for name, sign in direction.LEADS.items()
        ] + [dict(test_id="other", source="futures", slope=.02, decision="raw_p")])
        self.results.iloc[::-1].to_csv(self.folder / "results.csv", index=False)
        self.enterContext(patch.multiple(direction, SESSION_HASH=self.audit["session_hash"],
                                         PROTOCOLS={digest(protocol)},
                                         DISCOVERY_RESULTS=direction.results_hash(self.results)))

    def write_sessions(self):
        self.bars.to_parquet(self.root / "sessions.parquet", index=False)
        audit = dict(end_exclusive=str(direction.STOP.date()), sessions=len(self.bars),
                     session_hash=digest(self.bars.to_csv(index=False, lineterminator="\n")))
        (self.root / "manifest.json").write_text(json.dumps(audit), encoding="utf-8")
        return audit

    def test_self_consistent_revised_sessions_rejected(self):
        direction.sessions(self.root)
        self.bars.loc[1, "close"] -= .25
        revised = self.write_sessions()
        self.assertNotEqual(revised["session_hash"], self.audit["session_hash"])
        with self.assertRaises(ValueError):
            direction.sessions(self.root)
        with self.assertRaises(ValueError):
            direction.discovery_leads(self.folder, revised)

    def test_resolve_by_content_and_enforce_explicit_path(self):
        other = self.root / "discovery-a"
        other.mkdir()
        (other / "manifest.json").write_text(json.dumps(self.meta), encoding="utf-8")
        (other / "RESEARCH_PROTOCOL_V2.md").write_text("Revised", encoding="utf-8")
        self.results.to_csv(other / "results.csv", index=False)
        for requested in (None, self.folder):
            folder, meta, leads = direction.resolve_discovery(requested, self.audit)
            self.assertEqual(folder, self.folder)
            self.assertEqual(meta, self.meta)
            self.assertEqual(leads.test_id.tolist(), list(direction.LEADS))
        with self.assertRaises(ValueError):
            direction.resolve_discovery(other, self.audit)

    def test_result_hash_tolerates_roundoff_and_order_but_checks_rejected_rows(self):
        other = self.results.iloc[::-1].copy()
        other["slope"] += 1e-12
        self.assertEqual(direction.results_hash(other), direction.DISCOVERY_RESULTS)
        other.loc[other.test_id.eq("other"), "slope"] += .001
        other.to_csv(self.folder / "results.csv", index=False)
        with self.assertRaises(ValueError):
            direction.discovery_leads(self.folder, self.audit)

    def test_frozen_membership_and_sign_checked_even_with_matching_hash(self):
        for index, column, value in [(len(direction.LEADS), "decision", "provisional"),
                                     (0, "decision", "raw_p"), (0, "slope", -self.results.slope[0])]:
            with self.subTest(index=index, column=column):
                changed = self.results.copy()
                changed.loc[index, column] = value
                changed.to_csv(self.folder / "results.csv", index=False)
                with patch.object(direction, "DISCOVERY_RESULTS", direction.results_hash(changed)):
                    with self.assertRaises(ValueError):
                        direction.discovery_leads(self.folder, self.audit)

    def test_match_pin_extends_through_direction_period(self):
        days = pd.to_datetime(["2018-12-28", "2019-01-03"], utc=True)
        pairs = pd.DataFrame(dict(test_id=next(iter(direction.LEADS)), day=days,
                                 source_day=days - direction.DAY, available_at=days + pd.Timedelta("1h"),
                                 market_open=days + pd.Timedelta("14h30min"), percentile=[.1, .2]))
        calendar = pd.DataFrame(dict(day=days, source="futures", target=.3, scale=.01,
                                     **dict.fromkeys(direction.BASE, 1.)))
        pairs.iloc[:1].to_parquet(self.folder / "matches.parquet", index=False)
        calendar.iloc[:1].to_parquet(self.folder / "calendar.parquet", index=False)
        pin = digest(pairs[direction.MATCH].to_csv(index=False, lineterminator="\n"))
        with patch.object(direction, "HISTORICAL_MATCHES", pin):
            direction.verify(self.folder, calendar, pairs, direction.OPEN)
            with self.assertRaises(ValueError):
                direction.verify(self.folder, calendar.assign(target=.4), pairs, direction.OPEN)
            pairs.loc[1, "percentile"] = .9
            with self.assertRaises(ValueError):
                direction.verify(self.folder, calendar, pairs, direction.OPEN)
