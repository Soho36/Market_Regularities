"""Run the frozen 2019–2021 direction check for original-futures v2 leads. Opens those years once."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_features import KEY, PLAN, registry, read_toml
from feature_plan import CONFIG, SYNC
from features import PRICES, calculate
from nq_sessions import ROOT, START, STOP
from run_v2 import design, supported
from staging import staging_directory
from v2_calendar import BASE, DAY, ENDS, HOUR, align, targets
from v2_stats import fit, forecasts

HERE = Path(__file__).resolve().parent
RULES = HERE / "DIRECTION_CHECK_V2.md"
RULES_SHA256 = "4ade2ed6c37d664fda81781fd077f3fc556b6314b7a5ff88ac9c1a660c3b8829"
DISCOVERY = "discovery-2cf249f04ad9"
LEADS = {"v2/GLBX.MDP3/NQ.v.0/mean_distance/5": 1, "v2/GLBX.MDP3/HG.v.0/upper_wick/1": 1,
         "v2/GLBX.MDP3/HE.v.0/log_return/1": -1}
OPEN = ENDS["futures"]
CODE = ("direction_v2.py", "v2_calendar.py", "features.py", "v2_stats.py", "run_v2.py", "nq_sessions.py")
MATCH = ["test_id", "source_day", "available_at", "day", "market_open", "percentile"]


def sessions(folder):
    """Audited sessions before 2022, verified against the audit manifest."""
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    bars = pd.read_parquet(folder / "sessions.parquet", filters=[("day", "<", STOP)])
    if (meta["end_exclusive"] != str(STOP.date()) or len(bars) != meta["sessions"]
            or bars.day.min() != START or bars.day.max() != STOP - DAY):
        raise ValueError("Unexpected session coverage")
    if hashlib.sha256(bars.to_csv(index=False, lineterminator="\n").encode()).hexdigest() != meta["session_hash"]:
        raise ValueError("Session archive changed")
    return bars, meta


def source_through(source, end):
    """The discovery source reader with an explicit exclusive target end."""
    start = pd.Timestamp(read_toml(CONFIG / f"{source}.toml")["start"], tz="UTC")
    stop = end - DAY
    grid = pd.read_parquet(
        SYNC / "source_calendar.parquet",
        filters=[("source_file", "==", source), ("source_day", ">=", start), ("source_day", "<", stop)],
        columns=KEY + ["source_day", "day_type", "status", "contract_changed", "available_at"])
    price = pd.read_parquet(
        SYNC.parent / f"{source}.parquet",
        filters=[("ts_event", ">=", start), ("ts_event", "<", stop)],
        columns=KEY + ["ts_event", "instrument_id"] + PRICES).rename(columns={"ts_event": "source_day"})
    joined = grid.merge(price, how="outer", on=KEY + ["source_day"], validate="one_to_one")
    observed = ~joined.status.isin(["missing", "outside_history"])
    if (joined.status.isna().any() or not observed.eq(joined.instrument_id.notna()).all()
            or not joined.available_at.eq(joined.source_day + DAY + HOUR).all()):
        raise ValueError("Daily inputs disagree with the one-hour availability model")
    return joined


def build(folder, test_ids, end):
    """Frozen definitions for listed original-futures slots and accepted targets before end."""
    if end > STOP:
        raise ValueError("Later stages stay closed")
    bars, audit = sessions(folder)
    plan = read_toml(PLAN)
    tests = registry(SYNC.parent, plan)
    tests["test_id"] = tests.test_id.str.replace("v1/", "v2/", regex=False)
    tests = tests[tests.test_id.isin(test_ids)]
    if len(tests) != len(set(test_ids)) or not tests.source.eq("futures").all():
        raise ValueError("Unexpected frozen tests")
    calendar = targets(bars[bars.day.lt(end)])
    markets = source_through("futures", end).groupby(KEY)
    pairs = pd.concat([align(calculate(markets.get_group(key), group, plan)[
        ["test_id", "source_day", "available_at", "percentile"]], calendar, end)
        for key, group in tests.groupby(KEY)], ignore_index=True)
    return calendar, pairs, audit


def verify(discovery, calendar, pairs, start):
    """Before start, inputs must reproduce the discovery run exactly."""
    old = pd.read_parquet(discovery / "matches.parquet", columns=MATCH)
    old = old[old.test_id.isin(pairs.test_id.unique()) & old.day.lt(start)]
    new = pairs.loc[pairs.day.lt(start), MATCH]
    keys = ["test_id", "day"]
    same = old.sort_values(keys).reset_index(drop=True).equals(new.sort_values(keys).reset_index(drop=True))
    columns = ["day", "target", "scale"] + BASE
    reference = pd.read_parquet(discovery / "calendar.parquet")
    reference = reference.loc[reference.source.eq("futures") & reference.day.lt(start), columns]
    mine = calendar.loc[calendar.day.lt(start), columns]
    if not same or not reference.reset_index(drop=True).equals(mine.reset_index(drop=True)):
        raise ValueError("Frozen inputs no longer reproduce discovery")


def check(leads, pairs, start, end):
    """Same slope sign and positive pooled forecast improvement over [start, end)."""
    rows, years = [], []
    for lead in leads.itertuples():
        sample = pairs[pairs.test_id.eq(lead.test_id)].sort_values("day")
        window = sample[sample.day.ge(start) & sample.day.lt(end)]
        enough, counts = supported(window)
        row = dict(test_id=lead.test_id, discovery_slope=lead.slope, n=len(window),
                   **dict(zip(("mon", "tue", "wed", "thu", "fri"), counts)))
        rows.append(row)
        if not enough:
            row["decision"] = "insufficient_support"
            continue
        try:
            stats = fit(*design(window))
        except ValueError as exc:
            row["decision"] = str(exc)
            continue
        base, x, y, _ = design(sample)
        folds = [f for f in forecasts(base, x, y, sample.day.dt.year.to_numpy())
                 if start.year <= f["year"] < end.year]
        years.extend(dict(test_id=lead.test_id, **f,
                          gain_pct=100 * (1 - f["extended_sse"] / f["baseline_sse"])) for f in folds)
        ref = sum(f["baseline_sse"] for f in folds)
        ext = sum(f["extended_sse"] for f in folds)
        gain = 100 * (1 - ext / ref) if ref > 0 else np.nan
        same = np.sign(stats["slope"]) == np.sign(lead.slope)
        row.update(stats, folds=len(folds), gain_pct=gain, same_sign=bool(same),
                   decision=("few_folds" if len(folds) < 2 else "sign_flip" if not same
                             else "survives" if gain > 0 else "no_gain"))
    return pd.DataFrame(rows), pd.DataFrame(years)


def report(table, years, start, end):
    names = {t: t.split("/")[2].removesuffix(".v.0") + " " + " ".join(t.split("/")[3:]).replace("_", " ")
             for t in table.test_id}
    lines = [f"# Direction check {start.date()} to {(end - DAY).date()}", "",
             "Pass rule, frozen before opening: the same slope sign as discovery and positive pooled "
             "forecast improvement from annual refits. P-values and intervals are descriptive.", "",
             "| Lead | Discovery slope | Check slope | 95% interval | Calibrated p | Dates | Forecast gain | Decision |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |"]
    for r in table.itertuples():
        if r.decision in ("insufficient_support", "singular", "invalid_se"):
            lines.append(f"| {names[r.test_id]} | {r.discovery_slope:+.3f} | | | | {r.n} | | {r.decision} |")
            continue
        lines.append(f"| {names[r.test_id]} | {r.discovery_slope:+.3f} | {r.slope:+.3f} | "
                     f"{r.lo:+.3f} to {r.hi:+.3f} | {r.p_4w:.3f} | {r.n} | {r.gain_pct:+.2f}% | {r.decision} |")
    if len(years):
        lines += ["", "Forecast gain by year, training on all earlier years:", "",
                  "| Lead | " + " | ".join(str(y) for y in sorted(years.year.unique())) + " |",
                  "| --- |" + " ---: |" * years.year.nunique()]
        for test_id, group in years.groupby("test_id", sort=False):
            gains = group.set_index("year").gain_pct
            lines.append(f"| {names[test_id]} | " + " | ".join(f"{gains.get(y, np.nan):+.2f}%"
                                                              for y in sorted(years.year.unique())) + " |")
    return "\n".join(lines) + "\n"


def run(folder):
    rules = RULES.read_text(encoding="utf-8")
    if hashlib.sha256(rules.encode()).hexdigest() != RULES_SHA256:
        raise ValueError("Direction rules changed after freezing")
    discovery = ROOT / DISCOVERY
    meta = json.loads((discovery / "manifest.json").read_text(encoding="utf-8"))
    results = pd.read_csv(discovery / "results.csv")
    leads = results[results.decision.eq("provisional")].set_index("test_id").loc[list(LEADS)].reset_index()
    if (sorted(meta["provisional"]) != sorted(LEADS) or not leads.source.eq("futures").all()
            or not (np.sign(leads.slope) == leads.test_id.map(LEADS)).all()):
        raise ValueError("Discovery leads differ from the frozen list")
    calendar, pairs, audit = build(folder, list(LEADS), STOP)
    verify(discovery, calendar, pairs, OPEN)
    table, years = check(leads, pairs, OPEN, STOP)
    digest = hashlib.sha256(rules.encode() + meta["digest"].encode())
    for name in CODE:
        digest.update((HERE / name).read_text(encoding="utf-8").encode())
    for df in (calendar, pairs):
        digest.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    survivors = {t: int(LEADS[t]) for t in table.test_id[table.decision.eq("survives")]}
    manifest = dict(stage="direction", digest=digest.hexdigest(), discovery=meta["digest"],
                    rules_sha256=RULES_SHA256, audit=audit["digest"], start=str(OPEN.date()),
                    end_exclusive=str(STOP.date()), leads=LEADS, survivors=survivors)
    output = ROOT / ("direction-" + digest.hexdigest()[:12])
    if not output.exists():
        with staging_directory(ROOT) as stage:
            table.to_csv(stage / "results.csv", index=False)
            years.to_csv(stage / "forecast_years.csv", index=False)
            pairs.loc[pairs.day.ge(OPEN), MATCH].to_parquet(stage / "matches.parquet", index=False)
            (stage / RULES.name).write_bytes(RULES.read_bytes())
            (stage / "REPORT.md").write_text(report(table, years, OPEN, STOP), encoding="utf-8")
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stage.rename(output)
    print((output / "REPORT.md").read_text(encoding="utf-8"), output, sep="\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    run(parser.parse_args().sessions)
