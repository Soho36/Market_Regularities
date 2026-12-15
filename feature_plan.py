"""Enumerate the v1 tests and check their calendar support without opening OHLCV."""

import hashlib
import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config"
PLAN = CONFIG / "feature_plan_v1.toml"
SYNC = ROOT / "data" / "daily" / "sync"
KEY = ["dataset", "symbol"]
STAGES = ["discovery", "validation", "confirmation"]


def read_toml(path):
    with path.open("rb") as file:
        return tomllib.load(file)


def enumerate_plan(plan):
    rows = []
    for source, policy in plan["sources"].items():
        req = read_toml(CONFIG / f"{source}.toml")
        if req["schema"] != "ohlcv-1d" or policy["scope"] not in {"full", "single_bar"}:
            raise ValueError(f"Unexpected source policy for {source}")
        for symbol in sorted(req["symbols"]):
            for name, spec in plan["features"].items():
                for w in spec["windows"]:
                    bars = w + spec.get("extra_bars", 0)
                    if policy["scope"] == "single_bar" and bars != 1:
                        continue
                    uid = f"{plan['version']}/{req['dataset']}/{symbol}/{name}/{w}"
                    rows.append(dict(
                        test_id=uid, source=source, dataset=req["dataset"], symbol=symbol,
                        family=spec["family"], feature=name, window=w, required_bars=bars,
                        formula=spec["formula"], target=plan["target"], outcome=plan["outcome"],
                        lag_days=plan["lag_days"], tail_fraction=plan["tail_fraction"],
                        discovery_end_exclusive=policy["discovery_end_exclusive"],
                    ))
    tests = pd.DataFrame(rows)
    if len(tests) != plan["planned_tests"] or tests.test_id.duplicated().any():
        raise ValueError("Unexpected test count or duplicate ID. Review and version the plan.")
    return tests


def calendar_ready(grid, bars, history, limit):
    """Upper bound for a single source. Never compress away a missing regular date."""
    grid = grid.sort_values("source_day")
    # Count changes before selecting regular days, including Sunday rolls.
    segment = grid.contract_changed.fillna(False).astype(bool).cumsum()
    regular = grid.loc[grid.day_type.eq("regular")]
    segment = segment.loc[regular.index]
    complete = regular.status.eq("ok").rolling(bars).sum().eq(bars)
    same_contract = segment.eq(segment.shift(bars - 1))
    possible = complete & same_contract
    # Rank reference uses prior source positions, regardless of NQ target eligibility.
    prior_count = possible.shift(1, fill_value=False).rolling(limit, min_periods=1).sum()
    return regular.loc[possible & prior_count.ge(history), "source_day"]


def support(tests, plan, sync=SYNC):
    """Count potential observations by cutoff date. Do not read the reserved period."""
    split = pd.Timestamp(plan["confirmation_start"], tz="UTC")
    stop = pd.Timestamp(plan["holdout_start"], tz="UTC")
    lag = pd.Timedelta(days=plan["lag_days"])
    buffer = pd.Timedelta(hours=plan["buffer_hours"])
    datasets = sorted(tests.dataset.unique())
    grid = pd.read_parquet(
        sync / "source_calendar.parquet",
        columns=KEY + ["source_day", "status", "day_type", "contract_changed", "available_at"],
        filters=[("source_day", "<", stop - lag), ("dataset", "in", datasets)],
    )
    pairs = pd.read_parquet(
        sync / f"lag{plan['lag_days']}.parquet",
        columns=KEY + ["source_day", "cutoff", "available_at"],
        filters=[("cutoff", "<", stop), ("primary_pair", "==", True), ("dataset", "in", datasets)],
    )
    for table in (grid, pairs):
        if table.duplicated(KEY + ["source_day"]).any():
            raise ValueError("Duplicate calendar key")
        expected = table.source_day + pd.Timedelta(days=1) + buffer
        if not table.available_at.eq(expected).all():
            raise ValueError("Calendar timing differs from the planned UTC availability model")
    if not (pairs.source_day.add(lag).eq(pairs.cutoff) & pairs.available_at.lt(pairs.cutoff)).all():
        raise ValueError("Pair violates the planned lag or cutoff")
    sources = grid.groupby(KEY)
    counts = []
    for (dataset, symbol), group in tests.groupby(KEY):
        source = sources.get_group((dataset, symbol))
        sample = pairs.loc[pairs.dataset.eq(dataset) & pairs.symbol.eq(symbol)]
        end = pd.Timestamp(group.discovery_end_exclusive.iloc[0], tz="UTC")
        for bars in group.required_bars.unique():
            ready = calendar_ready(source, bars, plan["history_values"], plan["history_limit"])
            days = sample.loc[sample.source_day.isin(ready), "cutoff"]
            counts.append(dict(
                dataset=dataset, symbol=symbol, required_bars=bars,
                discovery=int(days.lt(end).sum()),
                validation=int((days.ge(end) & days.lt(split)).sum()) if end < split else None,
                confirmation=int(days.ge(split).sum()),
            ))
    report = tests.merge(pd.DataFrame(counts), on=KEY + ["required_bars"], validate="many_to_one")
    report["validation"] = report.validation.astype("Int64")
    # This is a necessary bound, never a promise of enough high and low observations.
    report["calendar_possible"] = report[STAGES].min(axis=1) >= 2 * plan["minimum_per_tail"]
    return report


def main():
    plan = read_toml(PLAN)
    tests = enumerate_plan(plan)
    report = support(tests, plan)
    digest = hashlib.sha256()
    for path in [PLAN, ROOT / "FEATURE_PLAN.md", Path(__file__).resolve(),
                 *(CONFIG / f"{s}.toml" for s in plan["sources"])]:
        digest.update(path.read_text(encoding="utf-8").encode())
    digest.update(report.to_csv(index=False, lineterminator="\n").encode())
    folder = SYNC.parent / "plans" / f"{plan['version']}-{digest.hexdigest()[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    tests.to_csv(folder / "registry.csv", index=False)
    report[["test_id", *STAGES, "calendar_possible"]].to_csv(folder / "calendar_limits.csv", index=False)
    print(report.groupby("source").calendar_possible.agg(["size", "sum"]))
    print(f"{len(tests)} planned tests. Calendar upper bounds only.\n{folder}")


if __name__ == "__main__":
    main()
