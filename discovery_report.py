"""Write a compact Markdown review of one completed discovery run, using only its CSVs."""

import argparse
import json
from pathlib import Path

import pandas as pd


def describe(row):
    return f"{row.symbol.removesuffix('.v.0')} · {row.feature.replace('_', ' ')} ({row.window})"


def report(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    data = pd.read_csv(folder / "results.csv").sort_values(["p_4w", "test_id"])
    annual = pd.read_csv(folder / "annual.csv")
    tested = data[data.support_ok]
    hits = tested[tested.p_4w.le(meta["alpha"])]
    both = hits.p_8w.le(meta["alpha"]).sum()
    lines = [
        "# NQ daily direction · discovery",
        "",
        f"**{len(tested)} of {len(data)} comparisons** met the sample minimums. "
        f"{len(hits)} had an unadjusted four-week p-value at or below {meta['alpha']}. "
        f"After Holm correction across all {len(data)} slots, **{meta['holm_4w']} passed**. "
        f"With eight-week blocks, {both} of the original {len(hits)} remained nominally significant "
        f"and {meta['holm_8w']} of all tests passed correction.",
        "",
        f"The {meta['matched_rows']:,} matched rows share {meta['target_dates']:,} NQ dates. "
        "Related features frequently use the same observations. These are exploratory associations. "
        "The later direction check, confirmation and final tests have not been run.",
        "",
        "## Reading the comparison",
        "",
        "A bullish bar closes above its open. The source observation precedes the target by two UTC dates. "
        "Low and high mean the bottom and top fifths of each feature's historical rank. "
        "Percentages average Wednesday, Thursday and Friday equally. The baseline uses all eligible ranks "
        "for that comparison. Counts in parentheses are observations, not weights. "
        "The change is high minus low in percentage points.",
        "",
        "The original futures end in 2018. Bitcoin and the ETFs use discovery dates through 2021. "
        "An ETF wick is measured on its Nasdaq UTC bar, which may include extended hours. "
        "Each feature name ends with its lookback in scheduled regular dates.",
        "",
        "## Nominal results, ordered by four-week p-value",
        "",
        "| Source and feature | Baseline | Low | High | Change (pp) | 95% interval (pp) | Raw p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in hits.itertuples():
        lines.append(
            f"| {describe(row)} | {row.baseline_rate:.1%} | {row.low_rate:.1%} ({row.low}) "
            f"| {row.high_rate:.1%} ({row.high}) | {row.delta_pp:+.1f} "
            f"| {row.ci_low_pp_4w:+.1f} to {row.ci_high_pp_4w:+.1f} "
            f"| {row.p_4w:.5f} | {row.holm_4w:.4f} |"
        )
    lines.extend([
        "",
        "The intervals are individual bootstrap intervals. They do not account for selection or multiple testing.",
        "",
        "## Annual changes for the first five rows",
        "",
        "These are descriptive breakdowns of the same observations. A dash indicates missing coverage "
        "or an empty high or low group on at least one weekday. Small yearly samples can be noisy.",
        "",
    ])
    if len(hits):
        top = hits.head(5)
        years = annual[annual.test_id.isin(top.test_id)].pivot(
            index="year", columns="test_id", values="delta_pp"
        ).reindex(columns=top.test_id)
        lines.append("| Year | " + " | ".join(describe(row) for row in top.itertuples()) + " |")
        lines.append("|---|" + "---:|" * len(top))
        for year, values in years.iterrows():
            cells = ["—" if pd.isna(x) else f"{x:+.1f}" for x in values]
            lines.append(f"| {year} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "## Reproducibility",
        "",
        f"Plan `{meta['plan_id']}` · run `{meta['run_digest'][:12]}` · seed {meta['seed']} · "
        f"{meta['replicates']:,} paired circular block resamples per block length.",
        "",
        "[Full registry results](results.csv) · [Annual counts and rates](annual.csv) · "
        "[Weekday counts and rates](weekday.csv) · [Recorded directions](directions.csv) · "
        "[Run metadata](manifest.json)",
    ])
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
