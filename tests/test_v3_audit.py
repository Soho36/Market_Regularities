"""Synthetic intraday audit. No archive or API access."""

import io
import unittest

import numpy as np
import pandas as pd

from v3_audit import STOP, MINUTE, csv_prefix, dbn_prefix, select, session_slots


def schedule():
    days = pd.bdate_range("2018-03-08", periods=5, tz="UTC", name="day")
    local = days.tz_localize(None) + pd.Timedelta("9h30min")
    start = local.tz_localize("America/New_York").tz_convert("UTC")
    return pd.DataFrame(dict(market_open=start, market_close=start + pd.Timedelta(minutes=390),
                             condition="available"), index=days)


def contract(slot, name, volume, count=390):
    return pd.DataFrame(dict(slot=slot, minute=np.arange(count), instrument_id=ord(name[2]),
                             contract=name, volume=volume, open=100., high=102., low=99., close=101.))


class IntradayAuditTests(unittest.TestCase):
    def test_strict_prefixes(self):
        stream = io.BytesIO(b"ts_event,value\n2018-12-31T21:59:00Z,1\n2019-01-01T00:00:00Z,2\n"
                            b"2019-01-01T00:01:00Z,3\n")
        self.assertEqual(csv_prefix(stream).read(), b"ts_event,value\n2018-12-31T21:59:00Z,1\n")
        self.assertTrue(stream.readline().startswith(b"2019-01-01T00:01:00Z"))
        records = np.array([(1, STOP.value-MINUTE), (2, STOP.value), (3, STOP.value+MINUTE)],
                           dtype=[("id", "i8"), ("ts_event", "u8")])
        self.assertEqual(dbn_prefix(records)["id"].tolist(), [1])
        with self.assertRaises(ValueError):
            dbn_prefix(records[:1])
        with self.assertRaises(ValueError):
            csv_prefix(io.BytesIO(b"ts_event,value\n2018-12-31T21:59:00Z,1\n"))

    def test_session_grid_and_dst(self):
        cal = schedule()
        self.assertEqual(cal.market_open.dt.hour.tolist(), [14, 14, 13, 13, 13])
        ts = np.array([s.value + i*MINUTE for s in cal.market_open for i in (-1, 0, 389, 390)])
        keep, slots, minutes = session_slots(ts, cal)
        self.assertEqual(keep.tolist(), [False, True, True, False]*5)
        self.assertEqual(slots.tolist(), np.repeat(np.arange(5), 2).tolist())
        self.assertEqual(minutes.tolist(), [0, 389]*5)
        with self.assertRaises(ValueError):
            session_slots(ts[::-1], cal)
        with self.assertRaises(ValueError):
            session_slots(ts+1, cal)
        with self.assertRaises(ValueError):
            session_slots(np.append(ts, STOP.value), cal)

    def test_previous_volume_never_current_leader(self):
        frames = [contract(0, "ESH8", 10), contract(0, "ESM8", 3), contract(0, "ESH8-ESM8", 100),
                  contract(1, "ESH8", 1), contract(1, "ESM8", 100),
                  contract(2, "ESH8", 100), contract(2, "ESM8", 1),
                  contract(3, "ESH8", 1, 389), contract(3, "ESM8", 1),
                  contract(4, "ESM8", 10)]
        audit, minutes = select(pd.concat(frames, ignore_index=True), schedule(), "ES")
        self.assertEqual(audit.status.tolist(), ["no_previous_leader", "ok", "ok", "incomplete", "ok"])
        self.assertEqual(audit.contract.iloc[1:].tolist(), ["ESH8", "ESM8", "ESH8", "ESM8"])
        self.assertEqual(minutes.groupby("day").size().tolist(), [390, 390, 390])
        self.assertTrue(audit.roll.iloc[2])

    def test_late_start_quality_and_missingness(self):
        cal = schedule()
        cal.loc[cal.index[2], "condition"] = "degraded"
        raw = pd.concat([contract(i, "ESH8", 10) for i in range(1, 5)], ignore_index=True)
        audit, _ = select(raw, cal, "ES")
        self.assertEqual(audit.status.tolist(),
                         ["before_history", "no_previous_leader", "quality", "no_previous_leader", "ok"])
        with self.assertRaises(ValueError):
            select(pd.concat([raw, raw.iloc[:1]]), cal, "ES")
        with self.assertRaises(ValueError):
            select(raw, cal, "NQ")

    def test_invalid_source_breaks_next_day_selection(self):
        raw = pd.concat([contract(i, "ESH8", 10) for i in range(5)], ignore_index=True)
        raw.loc[500, "low"] = 101.
        audit, rows = select(raw, schedule(), "ES")
        self.assertEqual(audit.status.tolist(), ["no_previous_leader", "invalid", "no_previous_leader",
                                                  "ok", "ok"])
        self.assertEqual(len(rows), 780)
