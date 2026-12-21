"""One preregistered copper confirmation. No alternative targets, dates or holdout mode."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

import direction_v2 as prior
from build_features import PLAN, read_toml, registry
from feature_plan import SYNC
from features import calculate
from nq_sessions import CONFIRM_END, ROOT, STOP, build_sessions
from staging import staging_directory
from v2_calendar import BASE, DAY, align, source_data, targets
from v2_stats import critical

HERE = Path(__file__).resolve().parent
PROTOCOL = "CONFIRMATION_V2.md"
LOCK = HERE / "confirmation_v2.lock.json"
FILES = (PROTOCOL, "DIRECTION_CHECK_V2.md", "RESEARCH_PROTOCOL_V2.md", "confirmation_v2.py",
         "direction_v2.py", "run_v2.py", "v2_stats.py", "v2_calendar.py", "features.py",
         "nq_sessions.py", "feature_plan.py", "build_features.py", "config/feature_plan_v1.toml",
         "config/futures.toml", "requirements.txt")
COPPER = "v2/GLBX.MDP3/HG.v.0/upper_wick/1"
ALPHA = .05


def freeze_files():
    return {name: hashlib.sha256((HERE / name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in FILES}


def verify_lock():
    receipt = json.loads(LOCK.read_text(encoding="utf-8"))
    if receipt["files"] != freeze_files() or receipt["survivors"] != {COPPER: 1}:
        raise ValueError("Frozen protocol or implementation changed")
    return receipt


def history(sessions, discovery, direction):
    """No confirmation prices are needed for this preflight."""
    rules = prior.RULES.read_text(encoding="utf-8")
    snapshot = (direction / prior.RULES.name).read_text(encoding="utf-8")
    manifest = json.loads((direction / "manifest.json").read_text(encoding="utf-8"))
    result = pd.read_csv(direction / "results.csv")
    if (hashlib.sha256(rules.encode()).hexdigest() != prior.RULES_SHA256 or snapshot != rules
            or manifest["stage"] != "direction" or manifest["rules_sha256"] != prior.RULES_SHA256
            or manifest["leads"] != prior.LEADS or manifest["survivors"] != {COPPER: 1}
            or result.loc[result.decision.eq("survives"), "test_id"].tolist() != [COPPER]
            or prior.results_hash(result) != prior.DIRECTION_RESULTS):
        raise ValueError("Frozen direction check differs")
    calendar, pairs, audit = prior.build(sessions, list(prior.LEADS), STOP)
    meta, _ = prior.discovery_leads(discovery, audit)
    if manifest["discovery"] != meta["digest"] or manifest["audit"] != audit["digest"]:
        raise ValueError("Direction, discovery and audit folders are from different runs")
    prior.verify(discovery, calendar, pairs, prior.OPEN)
    stored = pd.read_parquet(direction / "matches.parquet", filters=[("day", "<", STOP)])
    expected = pairs.loc[pairs.day.ge(prior.OPEN), prior.MATCH].reset_index(drop=True)
    if not expected.equals(stored.reset_index(drop=True)):
        raise ValueError("Direction match archive changed")
    return pairs.loc[pairs.test_id.eq(COPPER)].reset_index(drop=True), manifest


def copper_source(end):
    plan = read_toml(PLAN)
    tests = registry(SYNC.parent, plan)
    test = tests.loc[tests.test_id.eq(COPPER.replace("v2/", "v1/"))].copy()
    if len(test) != 1 or end not in (STOP, CONFIRM_END):
        raise ValueError("Invalid copper study")
    test["test_id"] = COPPER
    grid = source_data("futures", end=end, symbol="HG.v.0")
    if grid.empty or not grid.symbol.eq("HG.v.0").all() or grid.source_day.max() != end - 2*DAY:
        raise ValueError("Source outside study")
    return calculate(grid, test, plan)[["test_id", "source_day", "available_at", "percentile"]]


def extend(archive, reference):
    bars, audit = build_sessions(archive, CONFIRM_END)
    prefix = bars[bars.day.lt(STOP)].to_csv(index=False, lineterminator="\n").encode()
    if (hashlib.sha256(prefix).hexdigest() != prior.SESSION_HASH
            or bars.day.max() != CONFIRM_END - DAY):
        raise ValueError("NQ history changed or incomplete archive")
    calendar = targets(bars, end=CONFIRM_END)
    values = copper_source(CONFIRM_END)
    pairs = align(values, calendar, CONFIRM_END).reset_index(drop=True)
    old = pairs.loc[pairs.day.lt(STOP)].reset_index(drop=True)
    pd.testing.assert_frame_equal(old, reference, check_exact=True)
    return bars, pairs, audit


def decision(row):
    if (row["decision"] in {"insufficient_support", "singular", "invalid_se", "few_folds"}
            or not all(np.isfinite(row[k]) for k in ("gain_pct", "slope", "p_4w", "p_8w"))):
        return "inconclusive"
    if row["slope"] > 0 and row["gain_pct"] > 0 and max(row["p_4w"], row["p_8w"]) <= ALPHA:
        return "confirmed"
    return "failed"


def evaluate(pairs):
    """Condition on the historical positive sign. Fit only the specified confirmation window."""
    if (pairs.empty or not pairs.test_id.eq(COPPER).all() or pairs.day.ge(CONFIRM_END).any()
            or pairs.day.duplicated().any() or not pairs.day.is_monotonic_increasing
            or not pairs.available_at.eq(pairs.source_day + pd.Timedelta(hours=25)).all()
            or not pairs.available_at.lt(pairs.market_open).all()
            or not pairs.percentile.between(0, 1).all()
            or not pairs.source_day.eq(pairs.day - pd.offsets.BDay(1)).all()
            or not np.isfinite(pairs[[*BASE, "percentile", "target"]]).all().all()):
        raise ValueError("Invalid confirmation sample")
    # check() uses only the sign of this discovery slope. Use the actual frozen value.
    lead = pd.DataFrame([dict(test_id=COPPER, slope=0.09765584610386173)])
    table, years = prior.check(lead, pairs, STOP, CONFIRM_END)
    row = table.iloc[0].to_dict()
    row["screen_status"] = row["decision"]
    row["decision"] = decision(row)
    if "slope" in row:
        for lag in (4, 8):
            # One hypothesis. Its Holm adjusted p-value equals the original value.
            row[f"holm_{lag}w"] = row[f"p_{lag}w"]
            half = critical(ALPHA, row["weeks"], lag) * row[f"se_{lag}w"]
            row[f"lo_{lag}w"], row[f"hi_{lag}w"] = row["slope"] - half, row["slope"] + half
    return row, years


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_saved(output, receipt):
    meta = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    required = {"results.csv", "forecast_years.csv", "sessions.parquet", "model_rows.parquet",
                "audit.csv", PROTOCOL, LOCK.name}
    if (meta["freeze"] != receipt or meta["stage"] != "confirmation"
            or set(meta["artifacts"]) != required
            or any(file_hash(output / name) != checksum for name, checksum in meta["artifacts"].items())):
        raise ValueError("Saved confirmation changed. Do not rerun.")
    result = pd.read_csv(output / "results.csv")
    if result.test_id.tolist() != [COPPER] or result.decision.tolist() != [meta["decision"]]:
        raise ValueError("Saved decision disagrees with results")
    print(output, meta["decision"])
    return output


def run(archive, sessions, discovery, direction):
    receipt = verify_lock()
    output = ROOT / "confirmation-2022-2024"
    if output.exists():
        return read_saved(output, receipt)
    reference, parent = history(sessions, discovery, direction)
    # Exclusive claim before accessing any new outcomes. Keep the claim on interruption.
    claim = ROOT / "confirmation-2022-2024.started"
    with claim.open("x", encoding="utf-8") as file:
        started = datetime.now(UTC).isoformat()
        json.dump(dict(started=started, freeze=receipt), file, indent=2)
    bars, pairs, audit = extend(archive, reference)
    row, years = evaluate(pairs)
    window = bars.loc[bars.day.ge(STOP)]
    sample = pairs.loc[pairs.day.ge(STOP)]
    with staging_directory(ROOT) as stage:
        pd.DataFrame([row]).to_csv(stage / "results.csv", index=False)
        years.to_csv(stage / "forecast_years.csv", index=False)
        window.to_parquet(stage / "sessions.parquet", index=False)
        pairs.to_parquet(stage / "model_rows.parquet", index=False)
        log = window[["day", "contract", "roll", "minutes", "status"]].copy()
        log["matched"] = log.day.isin(sample.day)
        log.to_csv(stage / "audit.csv", index=False)
        (stage / PROTOCOL).write_bytes((HERE / PROTOCOL).read_bytes())
        (stage / LOCK.name).write_bytes(LOCK.read_bytes())
        meta = dict(stage="confirmation", freeze=receipt, started=started, direction=parent["digest"],
                    start=str(STOP.date()), end_exclusive=str(CONFIRM_END.date()), audit=audit,
                    scheduled=len(window), status=window.status.value_counts().to_dict(),
                    matched=len(sample), decision=row["decision"],
                    artifacts={p.name: file_hash(p) for p in stage.iterdir()})
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        stage.rename(output)
    print(pd.DataFrame([row]).to_string(index=False), years.to_string(index=False), sep="\n")
    return read_saved(output, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("discovery", type=Path)
    parser.add_argument("direction", type=Path)
    args = parser.parse_args()
    run(args.archive, args.sessions, args.discovery, args.direction)
