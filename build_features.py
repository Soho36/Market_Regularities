"""Build v1 discovery inputs and coverage diagnostics without computing target labels."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from feature_plan import CONFIG, KEY, PLAN, SYNC, enumerate_plan, read_toml
from features import PRICES, calculate

PLAN_ID = "v1-4061e6d8d451"
PLAN_SHA256 = "bffdf2c9af51223d345b773ab6c8df6643e3a9e1430d0cf70de9bd548c20ca2d"
DAY = pd.Timedelta(days=1)
WEEKDAYS = {2: "wed", 3: "thu", 4: "fri"}


def registry(daily, plan):
    path = daily / "plans" / PLAN_ID
    if hashlib.sha256(PLAN.read_text(encoding="utf-8").encode()).hexdigest() != PLAN_SHA256:
        raise ValueError("The v1 protocol changed. Review cutoffs and version before proceeding.")
    tests = enumerate_plan(plan)
    if tests.to_csv(index=False, lineterminator="\n") != (path / "registry.csv").read_text(encoding="utf-8"):
        raise ValueError("Registry changed. Review the study version before calculating features.")
    limits = pd.read_csv(path / "calendar_limits.csv", usecols=["test_id", "discovery"])
    return tests.merge(limits, on="test_id", validate="one_to_one", how="left")


def load_discovery(daily, source, plan):
    """Apply the split at the Parquet reader, using the target date for every bound."""
    start = pd.Timestamp(read_toml(CONFIG / f"{source}.toml")["start"], tz="UTC")
    end = pd.Timestamp(plan["sources"][source]["discovery_end_exclusive"], tz="UTC")
    lag = plan["lag_days"] * DAY
    bounds = [("source_day", ">=", start), ("source_day", "<", end - lag),
              ("source_file", "==", source)]
    grid = pd.read_parquet(
        daily / "sync/source_calendar.parquet", filters=bounds,
        columns=KEY + ["source_day", "day_type", "available_at", "status", "contract_changed"],
    )
    pairs = pd.read_parquet(
        daily / "sync" / f"lag{plan['lag_days']}.parquet",
        filters=bounds + [("primary_pair", "==", True), ("cutoff", "<", end)],
        columns=KEY + ["source_day", "cutoff", "available_at"],
    )
    prices = pd.read_parquet(
        daily / f"{source}.parquet",
        filters=[("ts_event", ">=", start), ("ts_event", "<", end - lag)],
        columns=KEY + ["ts_event", "instrument_id"] + PRICES,
    ).rename(columns={"ts_event": "source_day"})
    expected = DAY + pd.Timedelta(hours=plan["buffer_hours"])
    for table in (grid, pairs):
        if not (table.available_at.eq(table.source_day + expected)
                & table.available_at.lt(table.source_day + lag)).all():
            raise ValueError("Unexpected availability time or look-ahead")
    if not (pairs.cutoff.eq(pairs.source_day + lag) & pairs.cutoff.lt(end)
            & pairs.cutoff.dt.day_of_week.isin(WEEKDAYS)).all():
        raise ValueError("Unexpected discovery pairing")
    joined = grid.merge(prices, on=KEY + ["source_day"], how="outer", validate="one_to_one")
    observed = ~joined.status.isin(["missing", "outside_history"])
    if joined.status.isna().any() or not observed.eq(joined.instrument_id.notna()).all():
        raise ValueError("Audit and synchronization files disagree. Rebuild synchronization.")
    return joined, pairs


def summarize(matched, tests, minimum):
    """Count support on eligible dates only. No prices or direction labels are needed."""
    df = matched[["test_id", "cutoff", "bucket"]].copy()
    df["year"] = df.cutoff.dt.year
    df["pairs"] = 1
    for name in ("undefined", "no_history", "low", "middle", "high"):
        df[name] = df.bucket.eq(name).astype(int)
    weekday = df.cutoff.dt.day_of_week
    by_day = []
    for day, short in WEEKDAYS.items():
        for tail in ("low", "high"):
            col = f"{short}_{tail}"
            df[col] = df[tail] * weekday.eq(day)
            by_day.append(col)
    df = df.drop(columns=["cutoff", "bucket"])
    annual = df.groupby(["test_id", "year"], as_index=False).sum()
    totals = annual.drop(columns="year").groupby("test_id").sum()
    summary = tests[["test_id", "source", "family", "discovery"]].join(totals, on="test_id")
    summary[totals.columns] = summary[totals.columns].fillna(0).astype(int)
    summary["ranked"] = summary.low + summary.middle + summary.high
    if summary.discovery.isna().any() or (summary.ranked > summary.discovery).any():
        raise ValueError("Observed counts exceed or lack a registered calendar bound")
    summary["support_ok"] = (summary[["low", "high"]].min(axis=1).ge(minimum)
                             & summary[by_day].min(axis=1).ge(5))
    return summary, annual


def annual_ranges(features):
    """Source-year diagnostics before NQ alignment, with no change to thresholds."""
    daily = features[features.test_id.str.endswith("/mean_range/1")]
    return daily.groupby(["test_id", daily.source_day.dt.year.rename("year")]).agg(
        valid_days=("value", "count"), median_log_range=("value", "median"),
        ranked_days=("percentile", "count"), median_percentile=("percentile", "median"),
    ).reset_index()


def build(daily=SYNC.parent):
    plan = read_toml(PLAN)
    tests = registry(daily, plan)
    digest = hashlib.sha256()
    for path in (PLAN, Path(__file__), Path(__file__).with_name("features.py")):
        digest.update(path.read_text(encoding="utf-8").encode())
    digest.update(tests.to_csv(index=False, lineterminator="\n").encode())
    features, matches = [], []
    for source, definitions in tests.groupby("source"):
        grid, pairs = load_discovery(daily, source, plan)
        for table in (grid, pairs):
            digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
        markets = grid.groupby(KEY)
        for key, group in definitions.groupby(KEY):
            values = calculate(markets.get_group(key), group, plan)
            features.append(values)
            # Pair masks only select evaluation dates after rank calculation.
            sample = pairs.loc[pairs.dataset.eq(key[0]) & pairs.symbol.eq(key[1])]
            selected = values.merge(sample[["source_day", "available_at", "cutoff"]],
                                    on=["source_day", "available_at"], validate="many_to_one")
            if len(selected) != len(group) * len(sample):
                raise ValueError(f"Unmatched source dates for {key}")
            matches.append(selected)
    raw = pd.concat(features, ignore_index=True)
    matched = pd.concat(matches, ignore_index=True)
    summary, annual = summarize(matched, tests, plan["minimum_per_tail"])
    manifest = dict(plan_id=PLAN_ID, stage="discovery", input_digest=digest.hexdigest(),
                    end_exclusive={s: str(p["discovery_end_exclusive"]) for s, p in plan["sources"].items()},
                    tests=len(tests), source_rows=len(raw), paired_rows=len(matched),
                    ranked=int(summary.ranked.sum()), supported=int(summary.support_ok.sum()))
    parent = daily / "features" / PLAN_ID
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / ("discovery-" + digest.hexdigest()[:12])
    if output.exists():
        if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Different discovery results already exist at {output}")
    else:
        with TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "results"
            stage.mkdir()
            raw.to_parquet(stage / "source_features.parquet", index=False, compression="zstd")
            matched.to_parquet(stage / "discovery_pairs.parquet", index=False, compression="zstd")
            summary.to_csv(stage / "support.csv", index=False)
            annual.to_csv(stage / "annual_support.csv", index=False)
            annual_ranges(raw).to_csv(stage / "annual_ranges.csv", index=False)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stage.rename(output)
    print(summary.groupby("source").support_ok.agg(["size", "sum"]))
    print(json.dumps(manifest, indent=2))
    print(output)
    return output


if __name__ == "__main__":
    build()
