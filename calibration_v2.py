"""Synthetic null calibration and descriptive sensitivity checks on discovery dates."""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from nq_sessions import ROOT
from run_v2 import design, supported
from simulate_power import SEED, null_panels
from staging import staging_directory
from v2_calendar import BASE, ENDS, build_calendar
from v2_stats import LAGS, critical, fit

LEVELS = [.05, .05 / 3, .01, .001]
SHIFTS = 20


def synthetic(reps=60_000, seed=SEED + 1):
    """The registered synthetic design at zero slope, with more panels and stricter levels."""
    rows = []
    for n in (500, 750, 1500):
        for lags in LAGS:
            rng = np.random.default_rng([seed, n, lags])
            stat = np.concatenate([np.abs(np.divide(*null_panels(rng, min(500, reps - i), n, lags)))
                                   for i in range(0, reps, 500)])
            for level in LEVELS:
                normal = NormalDist().inv_cdf(1 - level / 2)
                rows.append(dict(check="synthetic", dates=n, lags=lags, level=level, pairs=reps,
                                 normal=(stat >= normal).mean(),
                                 calibrated=(stat >= critical(level, n // 5, lags)).mean(),
                                 se=sqrt(level * (1 - level) / reps)))
    return rows


def placebo(tests, pairs, shifts=SHIFTS):
    """Reproduce amendment 1. Row rotation can change weekdays and calendar gaps."""
    futures = set(tests.loc[tests.source.eq("futures"), "test_id"])
    rows = []
    for test_id, sample in pairs[pairs.test_id.isin(futures)].groupby("test_id"):
        if not supported(sample)[0]:
            continue
        base, x, y, weeks = design(sample.sort_values("day"))
        for j in range(1, shifts + 1):
            k = round(len(y) * j / (shifts + 1))
            try:
                stats = fit(np.roll(base, -k, axis=0), x, np.roll(y, -k), weeks)
            except ValueError:
                continue
            rows.append(dict(test_id=test_id, shift=j, n=len(y),
                             **{f"{kind}_{lag}": stats[f"p_{lag}w{suffix}"] for lag in LAGS
                                for kind, suffix in (("normal", "_normal"), ("calibrated", ""))}))
    return pd.DataFrame(rows)


def summarize(trials):
    """Reproduce the legacy summary. The cell-based SE ignores cross-cell dependence."""
    cluster = [trials.test_id.str.split("/").str[2], trials["shift"]]
    rows = []
    for lag in LAGS:
        for level in LEVELS:
            hits = {kind: trials[f"{kind}_{lag}"].le(level) for kind in ("normal", "calibrated")}
            groups = hits["calibrated"].groupby(cluster).mean()
            rows.append(dict(check="placebo", dates=int(trials.n.median()), lags=lag, level=level,
                             pairs=len(trials), normal=hits["normal"].mean(),
                             calibrated=hits["calibrated"].mean(),
                             se=groups.std() / sqrt(len(groups))))
    return rows


def week_matches(days, offset):
    """Exact day to day + offset weeks within the same sample, without wrapping."""
    if offset <= 0 or int(offset) != offset:
        raise ValueError("Expected a positive whole number of weeks")
    days = pd.DatetimeIndex(days)
    if (days.empty or not days.is_unique or not days.is_monotonic_increasing
            or days.max() >= ENDS["futures"] or (days.day_of_week > 4).any()):
        raise ValueError("Expected ordered, distinct original-futures discovery dates")
    later = days.get_indexer(days + pd.Timedelta(weeks=offset))
    earlier = np.flatnonzero(later >= 0)
    return earlier, later[earlier]


def calendar_trials(pairs, offsets=range(13, 261, 13)):
    """Keep the original baseline, NQ outcome and weekly spacing together on every shift."""
    rows = []
    for test_id, sample in pairs.groupby("test_id"):
        sample = sample.sort_values("day")
        if not supported(sample)[0]:
            continue
        base, x, y, weeks = design(sample)
        for offset in offsets:
            i, j = week_matches(sample.day, offset)
            row = dict(test_id=test_id, offset_weeks=offset, n=len(j))
            rows.append(row)
            if not supported(sample.iloc[j])[0]:
                row["status"] = "insufficient_support"
                continue
            try:
                stats = fit(base[j], x[i], y[j], weeks[j])
            except ValueError as exc:
                row["status"] = str(exc)
                continue
            row["status"] = "tested"
            for lag in LAGS:
                row[f"p_{lag}w"] = stats[f"p_{lag}w"]
                row[f"p_{lag}w_normal"] = stats[f"p_{lag}w_normal"]
    return pd.DataFrame(rows)


def calendar_rates(trials):
    """Show dispersion by offset. Trials share dates, so no independence-based SE."""
    rows = []
    for offset, block in trials.groupby("offset_weeks"):
        valid = block[block.status.eq("tested")]
        for lag in LAGS:
            for level in LEVELS:
                rows.append(dict(offset_weeks=offset, lags=lag, level=level,
                                 attempted=len(block), evaluated=len(valid),
                                 median_dates=valid.n.median(),
                                 normal=valid[f"p_{lag}w_normal"].le(level).mean() if len(valid) else np.nan,
                                 calibrated=valid[f"p_{lag}w"].le(level).mean() if len(valid) else np.nan))
    return pd.DataFrame(rows)


def review(discovery):
    """A separate, retrospective check on stored original-futures discovery observations."""
    meta = json.loads((discovery / "manifest.json").read_text(encoding="utf-8"))
    end = ENDS["futures"]
    if meta["stage"] != "discovery" or meta["end_exclusive"]["futures"] != str(end.date()):
        raise ValueError("Expected v2 discovery")
    results = pd.read_csv(discovery / "results.csv", usecols=["test_id", "source", "status", "n"])
    expected = results[results.source.eq("futures") & results.status.eq("tested")].set_index("test_id").n
    bounds = [("day", "<", end)]
    ranks = pd.read_parquet(discovery / "matches.parquet", columns=["test_id", "day", "percentile"],
                            filters=bounds + [("test_id", "in", list(expected.index))])
    target = pd.read_parquet(discovery / "calendar.parquet", columns=["day", "target", *BASE],
                             filters=bounds + [("source", "==", "futures"), ("ready", "==", True)])
    pairs = ranks.merge(target, on="day", validate="many_to_one")
    if expected.empty or not pairs.groupby("test_id").size().equals(expected.sort_index()):
        raise ValueError("Discovery counts changed")
    trials = calendar_trials(pairs)
    rates = calendar_rates(trials)
    content = trials.to_csv(index=False, lineterminator="\n").encode()
    digest = hashlib.sha256(meta["digest"].encode() + content).hexdigest()
    out = ROOT / ("calendar-placebo-" + digest[:12])
    if not out.exists():
        with staging_directory(ROOT) as stage:
            (stage / "trials.csv").write_bytes(content)
            rates.to_csv(stage / "rates.csv", index=False, lineterminator="\n")
            provenance = dict(discovery=meta["digest"], digest=digest, end_exclusive=str(end.date()))
            (stage / "manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
            stage.rename(out)
    print(trials.status.value_counts().to_string())
    print(rates.groupby(["lags", "level"]).calibrated.agg(["min", "median", "max"]).to_string())
    print(out)
    return out


def run(folder):
    tests, _, pairs = build_calendar(folder)
    trials = placebo(tests, pairs)
    table = pd.DataFrame(synthetic() + summarize(trials))
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "calibration.csv", index=False)
    print(f"{trials.test_id.nunique()} futures slots x {SHIFTS} shifts")
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Session audit folder, or discovery folder with --calendar-placebo")
    parser.add_argument("--calendar-placebo", action="store_true", help="Run the separate weekly-shift diagnostic")
    args = parser.parse_args()
    if args.calendar_placebo:
        review(args.folder)
    else:
        run(args.folder)
