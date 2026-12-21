"""Run the frozen 2019–2021 direction check for original-futures v2 leads. Opens those years once."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_features import KEY, PLAN, registry, read_toml
from feature_plan import SYNC
from features import calculate
from nq_sessions import ROOT, START, STOP
from run_v2 import design, supported
from staging import staging_directory
from v2_calendar import BASE, DAY, ENDS, align, targets, source_data
from v2_report import direction_report as report
from v2_stats import fit, forecasts

HERE = Path(__file__).resolve().parent
RULES = HERE / "DIRECTION_CHECK_V2.md"
RULES_SHA256 = "4ade2ed6c37d664fda81781fd077f3fc556b6314b7a5ff88ac9c1a660c3b8829"
# Content pins for the reviewed run. Folder names may differ on a clean checkout.
SESSION_HASH = "423a1a5a026d362dd000b52e4ec4673116cd20964ebfeb66aaec2e0f329430b7"
DISCOVERY_RESULTS = "b0c5978e5f51d01a692a656424c7e6b230db8f5273c9ac535f13c550d2a2e261"
DIRECTION_RESULTS = "db9cea284a46efbbc963ebbd10e5d02bf2badc8dc0dec0498ba750977c6b7ef6"
HISTORICAL_MATCHES = "9d187072e6e5aa93789d726d415d7ac793c737793720807c15487ec8916b3bbd"
PROTOCOLS = {
    "9df584d1d377894e2f10c44f2555981ff09e5571c4092eff668878f040b5bd78",
    "cc78a5f04ae7052c3675c6aec05a003468661069bd8aefdec2a23323bfa52ef5",
}
LEADS = {"v2/GLBX.MDP3/NQ.v.0/mean_distance/5": 1, "v2/GLBX.MDP3/HG.v.0/upper_wick/1": 1,
         "v2/GLBX.MDP3/HE.v.0/log_return/1": -1}
OPEN = ENDS["futures"]
CODE = ("direction_v2.py", "v2_calendar.py", "features.py", "v2_stats.py", "run_v2.py", "nq_sessions.py",
        "v2_report.py")
MATCH = ["test_id", "source_day", "available_at", "day", "market_open", "percentile"]


def sessions(folder):
    """Audited sessions before 2022, verified against the audit manifest."""
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    bars = pd.read_parquet(folder / "sessions.parquet", filters=[("day", "<", STOP)])
    if (meta["end_exclusive"] != str(STOP.date()) or len(bars) != meta["sessions"]
            or bars.day.min() != START or bars.day.max() != STOP - DAY):
        raise ValueError("Unexpected session coverage")
    if (meta["session_hash"] != SESSION_HASH
            or hashlib.sha256(bars.to_csv(index=False, lineterminator="\n").encode()).hexdigest() != SESSION_HASH):
        raise ValueError("Session archive changed")
    return bars, meta


def results_hash(frame):
    """Fingerprint all decision rows. Allow roundoff across numeric libraries."""
    canonical = frame.sort_values("test_id").to_csv(index=False, float_format="%.8f", lineterminator="\n")
    return hashlib.sha256(canonical.encode()).hexdigest()


def discovery_leads(discovery, audit):
    meta = json.loads((discovery / "manifest.json").read_text(encoding="utf-8"))
    results = pd.read_csv(discovery / "results.csv")
    leads = results[results.decision.eq("provisional")]
    protocol = (discovery / "RESEARCH_PROTOCOL_V2.md").read_text(encoding="utf-8")
    if (meta["stage"] != "discovery" or meta["protocol_sha256"] not in PROTOCOLS
            or hashlib.sha256(protocol.encode()).hexdigest() != meta["protocol_sha256"]
            or meta["audit"]["session_hash"] != SESSION_HASH or audit["session_hash"] != SESSION_HASH
            or results_hash(results) != DISCOVERY_RESULTS
            or sorted(meta["provisional"]) != sorted(LEADS) or sorted(leads.test_id) != sorted(LEADS)
            or not leads.source.eq("futures").all()
            or not (np.sign(leads.slope) == leads.test_id.map(LEADS)).all()):
        raise ValueError("Discovery archive differs from the frozen study")
    return meta, leads.set_index("test_id").loc[list(LEADS)].reset_index()


def resolve_discovery(folder, audit):
    if folder is not None:
        return folder, *discovery_leads(folder, audit)
    for candidate in sorted(ROOT.glob("discovery-*")):
        try:
            return candidate, *discovery_leads(candidate, audit)
        except (FileNotFoundError, ValueError, KeyError):
            continue
    raise ValueError("No matching discovery found. Rebuild discovery or specify --discovery.")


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
    markets = source_data("futures", end=end).groupby(KEY)
    pairs = pd.concat([align(calculate(markets.get_group(key), group, plan)[
        ["test_id", "source_day", "available_at", "percentile"]], calendar, end)
        for key, group in tests.groupby(KEY)], ignore_index=True)
    return calendar, pairs, audit


def verify(discovery, calendar, pairs, start):
    """Before start, inputs must reproduce the discovery run exactly."""
    history = pairs[MATCH].sort_values(["test_id", "day"]).to_csv(index=False, lineterminator="\n")
    if hashlib.sha256(history.encode()).hexdigest() != HISTORICAL_MATCHES:
        raise ValueError("Frozen matches through 2021 changed")
    old = pd.read_parquet(discovery / "matches.parquet", columns=MATCH)
    old = old[old.test_id.isin(LEADS) & old.day.lt(start)]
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
                          gain_pct=(100 * (1 - f["extended_sse"] / f["baseline_sse"])
                                    if f["baseline_sse"] > 0 else np.nan)) for f in folds)
        ref = sum(f["baseline_sse"] for f in folds)
        ext = sum(f["extended_sse"] for f in folds)
        gain = 100 * (1 - ext / ref) if ref > 0 else np.nan
        same = np.sign(stats["slope"]) == np.sign(lead.slope)
        row.update(stats, folds=len(folds), gain_pct=gain, same_sign=bool(same),
                   decision=("few_folds" if len(folds) < 2 else "sign_flip" if not same
                             else "survives" if gain > 0 else "no_gain"))
    return pd.DataFrame(rows), pd.DataFrame(years)


def run(folder, discovery=None):
    rules = RULES.read_text(encoding="utf-8")
    if hashlib.sha256(rules.encode()).hexdigest() != RULES_SHA256:
        raise ValueError("Direction rules changed after freezing")
    calendar, pairs, audit = build(folder, list(LEADS), STOP)
    discovery, meta, leads = resolve_discovery(discovery, audit)
    verify(discovery, calendar, pairs, OPEN)
    table, years = check(leads, pairs, OPEN, STOP)
    if results_hash(table) != DIRECTION_RESULTS:
        raise ValueError("Direction results no longer match the historical decisions")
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
    parser.add_argument("--discovery", type=Path)
    args = parser.parse_args()
    run(args.sessions, args.discovery)
