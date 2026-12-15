"""Evaluate the frozen v1 discovery stage only. No validation or holdout mode."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_features import PLAN_ID, build, registry, summarize
from discovery_stats import REPLICATES, SEED, bootstrap, holm, rates, week_counts
from feature_plan import PLAN, SYNC, read_toml
from staging import staging_directory

DAY = pd.Timedelta(days=1)


def eligible_rows(pairs, tests, plan):
    """Fail closed on stale pairs, split violations, or inconsistent tail assignments."""
    if pairs.duplicated(["test_id", "cutoff"]).any():
        raise ValueError("Duplicate cutoff")
    ends = pd.to_datetime(tests.set_index("test_id").discovery_end_exclusive, utc=True)
    if not pairs.cutoff.lt(pairs.test_id.map(ends)).all():
        raise ValueError("Unknown ID or target outside discovery")
    if not (pairs.cutoff.eq(pairs.source_day + DAY * plan["lag_days"])
            & pairs.cutoff.eq(pairs.cutoff.dt.normalize())
            & pairs.cutoff.dt.day_of_week.isin([2, 3, 4])
            & pairs.available_at.eq(pairs.source_day + DAY + pd.Timedelta(hours=plan["buffer_hours"]))
            & pairs.available_at.lt(pairs.cutoff)).all():
        raise ValueError("Invalid source timing")
    rank = pairs.percentile
    tail = plan["tail_fraction"]
    expected = np.select([rank.isna(), rank.le(tail), rank.ge(1-tail)],
                         ["absent", "low", "high"], default="middle")
    actual = pairs.bucket.replace({"no_history": "absent", "undefined": "absent"})
    if not actual.eq(expected).all() or not rank.dropna().between(0, 1).all():
        raise ValueError("Invalid percentile bucket")
    support, _ = summarize(pairs, tests, plan["minimum_per_tail"])
    ids = support.loc[support.support_ok, "test_id"]
    ranked = pairs.loc[pairs.test_id.isin(ids) & rank.notna(), ["test_id", "cutoff", "bucket"]]
    return ranked, support


def load_labels(daily, dates, target):
    """Read NQ prices only on specifically requested discovery outcome dates."""
    labels = pd.read_parquet(
        daily / "futures.parquet",
        filters=[("dataset", "==", "GLBX.MDP3"), ("symbol", "==", target),
                 ("ts_event", "in", dates.tolist())],
        columns=["ts_event", "open", "close", "condition", "bar_valid", "contract_changed"],
    ).rename(columns={"ts_event": "cutoff"})
    if (len(labels) != len(dates) or set(labels.cutoff) != set(dates)
            or not labels.condition.eq("available").all() or not labels.bar_valid.all()
            or labels.contract_changed.any() or not np.isfinite(labels[["open", "close"]]).all().all()):
        raise ValueError("Missing or unusable NQ bars")
    labels["up"] = labels.close.gt(labels.open).astype(int)
    return labels[["cutoff", "up"]].sort_values("cutoff")


def prepare(daily, folder, plan):
    tests = registry(daily, plan)
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    pairs = pd.read_parquet(folder / "discovery_pairs.parquet",
                            columns=["test_id", "source_day", "available_at", "cutoff", "percentile", "bucket"])
    ranked, support = eligible_rows(pairs, tests, plan)
    pd.testing.assert_frame_equal(support, pd.read_csv(folder / "support.csv"), check_dtype=False)
    if (meta["stage"] != "discovery" or meta["plan_id"] != PLAN_ID
            or len(pairs) != meta["paired_rows"] or support.support_ok.sum() != meta["supported"]):
        raise ValueError("Unexpected feature manifest")
    # Discovery end dates are enforced above per test before loading any labels.
    dates = pd.DatetimeIndex(ranked.cutoff.unique()).sort_values()
    labels = load_labels(daily, dates, plan["target"])
    rows = ranked.merge(labels, on="cutoff", validate="many_to_one")
    details = tests[["test_id", "symbol", "feature", "window", "discovery_end_exclusive"]]
    return rows, support.merge(details, validate="one_to_one"), meta


def evaluate(rows, support, replicates=REPLICATES):
    observed, weekdays = rates(rows)
    annual, _ = rates(rows, annual=True)
    cube = week_counts(rows, observed.index)
    results = support.set_index("test_id").join(observed)
    if not results.support_ok.eq(results.delta_pp.notna()).all():
        raise ValueError("Effect computed for wrong test IDs")
    for length in (4, 8):
        print(f"Resampling {replicates:,} times with {length}-week blocks", flush=True)
        stats = bootstrap(cube, observed.delta_pp, length, replicates)
        results = results.join(stats)
        results[f"holm_{length}w"] = holm(results[f"p_{length}w"])
    results["direction"] = np.select(
        [results.delta_pp.gt(0), results.delta_pp.lt(0), results.delta_pp.eq(0)],
        ["positive", "negative", "zero"], default="untested",
    )
    results["status"] = np.select(
        [~results.support_ok, results.undefined_4w.gt(0.05), results.delta_pp.eq(0)],
        ["insufficient_support", "inconclusive", "zero_difference"], default="discovery_only",
    )
    return results.reset_index(), weekdays, annual.reset_index()


def main():
    daily = SYNC.parent
    plan = read_toml(PLAN)
    rows, support, meta = prepare(daily, build(daily), plan)
    results, weekdays, annual = evaluate(rows, support)
    digest = hashlib.sha256(meta["input_digest"].encode())
    digest.update(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes())
    for path in (Path(__file__), Path(__file__).with_name("discovery_stats.py")):
        digest.update(path.read_text(encoding="utf-8").encode())
    manifest = dict(
        stage="discovery", plan_id=PLAN_ID, feature_digest=meta["input_digest"],
        run_digest=digest.hexdigest(), end_exclusive=meta["end_exclusive"],
        tests=len(results), tested=int(results.support_ok.sum()), matched_rows=len(rows),
        target_dates=rows.cutoff.nunique(), replicates=REPLICATES, block_weeks=[4, 8], seed=SEED,
        holm_family=len(results), alpha=plan["family_alpha"],
        nominal_4w=int(results.p_4w.le(plan["family_alpha"]).sum()),
        holm_4w=int(results.holm_4w.le(plan["family_alpha"]).sum()),
        holm_8w=int(results.holm_8w.le(plan["family_alpha"]).sum()),
    )
    folder = daily / "discovery" / PLAN_ID
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / digest.hexdigest()[:12]
    if not output.exists():
        with staging_directory(folder) as stage:
            results.sort_values(["p_4w", "test_id"]).to_csv(stage / "results.csv", index=False)
            weekdays.to_csv(stage / "weekday.csv", index=False)
            annual.to_csv(stage / "annual.csv", index=False)
            results[["test_id", "source", "status", "direction"]].to_csv(
                stage / "directions.csv", index=False)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stage.rename(output)
    print(json.dumps(manifest, indent=2))
    print(output)


if __name__ == "__main__":
    main()
