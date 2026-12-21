"""Run frozen v2 discovery only. No direction check, confirmation or final mode."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery_stats import holm
from nq_sessions import ROOT
from staging import staging_directory
from v2_calendar import BASE, ENDS, build_calendar
from v2_stats import fit, forecasts

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "RESEARCH_PROTOCOL_V2.md"


def supported(sample):
    """At least 250 matched dates and 25 of each weekday."""
    counts = sample.day.dt.day_of_week.value_counts().reindex(range(5), fill_value=0)
    return len(sample) >= 250 and counts.min() >= 25, counts


def design(sample):
    """Baseline terms, centered uniform rank, scaled outcome and calendar-week index."""
    monday = sample.day - pd.to_timedelta(sample.day.dt.day_of_week, unit="D")
    return (sample[BASE].to_numpy(float), (sample.percentile.to_numpy() - .5) * np.sqrt(12),
            sample.target.to_numpy(), (monday - monday.min()).dt.days.to_numpy() // 7)


def screen(results, pairs):
    """Apply the predeclared review rules without looking at any subsequent period."""
    ranked = results.sort_values(["gain_pct", "test_id"], ascending=[False, True])
    ranks = pairs.pivot(index="day", columns="test_id", values="percentile")
    chosen = []
    decisions = {}
    for test in ranked.itertuples():
        if test.status != "tested":
            reason = test.status
        elif test.p_4w > .05:
            reason = "raw_p"
        elif test.folds < 2:
            reason = "few_folds"
        elif not test.gain_pct > 0:
            reason = "no_gain"
        elif 3 * test.same_sign < 2 * test.folds:
            reason = "unstable"
        elif any(t.symbol == test.symbol for t in chosen):
            reason = "same_symbol"
        elif len(chosen) == 3:
            reason = "cap"
        else:
            reason = "provisional"
            for t in chosen:
                corr = ranks[test.test_id].corr(ranks[t.test_id], min_periods=100)
                if not np.isfinite(corr) or abs(corr) >= .8:
                    reason = "redundant_or_low_overlap"
                    break
            if reason == "provisional":
                chosen.append(test)
        decisions[test.test_id] = reason
    return results.test_id.map(decisions)


def evaluate(tests, pairs):
    dates = pairs.day
    limits = tests.set_index("test_id").source.map(ENDS)
    if (not dates.lt(pairs.test_id.map(limits)).all()
            or pairs.duplicated(["test_id", "day"]).any()
            or not pairs.available_at.lt(pairs.market_open).all()):
        raise ValueError("Invalid discovery pairs")
    groups = {name: sample for name, sample in pairs.groupby("test_id")}
    rows, annual = [], []
    for t in tests.itertuples():
        sample = groups.get(t.test_id, pairs.iloc[:0])
        enough, counts = supported(sample)
        row = dict(test_id=t.test_id, source=t.source, symbol=t.symbol, feature=t.feature,
                   window=t.window, n=len(sample), **dict(zip(("mon", "tue", "wed", "thu", "fri"), counts)))
        rows.append(row)
        if not enough:
            row["status"] = "insufficient_support"
            continue
        base, x, y, weeks = design(sample)
        try:
            stats = fit(base, x, y, weeks)
        except ValueError as exc:
            row["status"] = str(exc)
            continue
        folds = forecasts(base, x, y, sample.day.dt.year.to_numpy())
        annual.extend(dict(test_id=t.test_id, **f) for f in folds)
        ref = sum(f["baseline_sse"] for f in folds)
        ext = sum(f["extended_sse"] for f in folds)
        row.update(stats, status="tested", folds=len(folds),
                   same_sign=sum(f["annual_slope"] * stats["slope"] > 0 for f in folds),
                   evaluated=sum(f["evaluated"] for f in folds),
                   gain_pct=100 * (1 - ext / ref) if ref > 0 else np.nan)
    results = pd.DataFrame(rows)
    for lag in (4, 8):
        col = f"p_{lag}w"
        if col not in results:
            results[col] = np.nan
        results[f"holm_{lag}w"] = holm(results[col])
    if not results.status.eq("tested").any():
        raise ValueError("No supported tests")
    results["decision"] = screen(results, pairs)
    return results.sort_values(["p_4w", "test_id"]), pd.DataFrame(annual)


def run(folder):
    digest = hashlib.sha256()
    for name in (PROTOCOL.name, "nq_sessions.py", "v2_calendar.py", "features.py", "v2_stats.py",
                 "discovery_stats.py", "run_v2.py", "simulate_power.py", "calibration_v2.py"):
        digest.update((HERE / name).read_text(encoding="utf-8").encode())
    power = (ROOT / "power.csv").read_text(encoding="utf-8").encode()
    calibration = (ROOT / "calibration.csv").read_text(encoding="utf-8").encode()
    digest.update(power + calibration)
    audit = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    digest.update(audit["digest"].encode())
    tests, calendar, pairs = build_calendar(folder)
    for df in (tests, calendar, pairs):
        digest.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    result, annual = evaluate(tests, pairs)
    decile = np.minimum((pairs.percentile * 10).astype(int) + 1, 10)
    bins = pairs.groupby(["test_id", decile.rename("decile")]).target.agg(["size", "mean"])
    manifest = dict(stage="discovery", digest=digest.hexdigest(), audit=audit,
                    protocol_sha256=hashlib.sha256(PROTOCOL.read_text(encoding="utf-8").encode()).hexdigest(),
                    end_exclusive={key: str(end.date()) for key, end in ENDS.items()},
                    tests=len(result), tested=int(result.status.eq("tested").sum()),
                    matched=int(result.loc[result.status.eq("tested"), "n"].sum()),
                    nominal=int(result.p_4w.le(.05).sum()), corrected=int(result.holm_4w.le(.05).sum()),
                    provisional=result.loc[result.decision.eq("provisional"), "test_id"].tolist())
    output = ROOT / ("discovery-" + digest.hexdigest()[:12])
    if not output.exists():
        with staging_directory(ROOT) as stage:
            result.to_csv(stage / "results.csv", index=False)
            annual.to_csv(stage / "forecast_years.csv", index=False)
            bins.to_csv(stage / "deciles.csv")
            calendar.to_parquet(stage / "calendar.parquet", index=False)
            pairs[["test_id", "source_day", "available_at", "day", "market_open", "percentile"]].to_parquet(
                stage / "matches.parquet", index=False)
            (stage / PROTOCOL.name).write_bytes(PROTOCOL.read_bytes())
            (stage / "power.csv").write_bytes(power)
            (stage / "calibration.csv").write_bytes(calibration)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stage.rename(output)
    print(json.dumps(manifest, indent=2), output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    run(parser.parse_args().sessions)
