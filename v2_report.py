"""Create a self-contained, offline HTML view of a completed v2 discovery run."""

import argparse
import json
from html import escape
from pathlib import Path

import pandas as pd

STYLE = """
body{margin:0 auto;padding:32px 4%;max-width:1180px;font:16px/1.5 'Segoe UI',sans-serif;
color:#18314a;border-top:6px solid #087063}
h1,h2{line-height:1.2;letter-spacing:-.02em}h2{margin-top:2em;font-size:1.35rem}
p{max-width:95ch}a,strong{color:#08665c}a{margin-right:1em}
aside{background:#fff5da;border-left:4px solid #d59a21;padding:12px 18px}
small{font-weight:bold;letter-spacing:.08em;color:#087063}
div{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;
font-size:14px;text-align:right}th,td{padding:7px 10px;border-bottom:1px solid #dce5ec;white-space:nowrap}
th{background:#193648;color:white}tr:nth-child(even){background:#f2f6f9}
td:first-child,th:first-child{text-align:left;font-weight:600}tbody tr:hover{background:#d6f4eb}
summary{cursor:pointer;font-weight:bold;margin:1.5em 0}
@media print{@page{size:landscape}table{font-size:10px}th,td{padding:3px}th{color:black}
body{font-size:12px}div{overflow:visible}tr{break-inside:avoid}a{display:none}}
"""


def table(frame, formats=None):
    return "<div>" + frame.to_html(index=False, border=0, na_rep="—", justify="right",
                                   formatters=formats or {}) + "</div>"


def render(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    data = pd.read_csv(folder / "results.csv")
    annual = pd.read_csv(folder / "forecast_years.csv")
    power = pd.read_csv(folder / "power.csv")
    calibration = pd.read_csv(folder / "calibration.csv")
    audit = meta["audit"]
    if meta["stage"] != "discovery" or len(data) != meta["tests"]:
        raise ValueError("Expected a complete discovery run")
    names = (data.symbol.str.removesuffix(".v.0") + " · " +
             data.feature.str.replace("_", " ") + " (" + data.window.astype(str) + ")")
    data.insert(0, "Feature", names)
    data = data.set_index("test_id")
    annual["Feature"] = annual.test_id.map(data.Feature)
    annual["improved"] = annual.extended_sse < annual.baseline_sse
    data["Better years"] = annual.groupby("test_id").improved.sum()
    data["Sign years"] = data.same_sign
    chosen = data[data.decision.eq("provisional")].sort_values("gain_pct", ascending=False)
    years = annual[annual.test_id.isin(chosen.index)].copy()
    years["gain"] = 100 * (1 - years.extended_sse / years.baseline_sse)
    yearly = years.pivot(index="Feature", columns="year", values="gain").reset_index().rename_axis(
        columns=None)
    labels = {"n":"Dates", "slope":"Slope", "gain_pct":"MSE reduction", "holm_4w":"Holm 4w",
              "holm_8w":"Holm 8w", "p_4w":"Raw p", "decision":"Decision", "folds":"Years"}
    formats = {"Slope":"{:+.4f}".format, "MSE reduction":"{:+.3f}%".format, "Raw p":"{:.6f}".format,
               "Holm 4w":"{:.4f}".format, "Holm 8w":"{:.4f}".format,
               **{k:"{:.0f}".format for k in ["Years", "Sign years", "Better years"]}}

    def summary(df, cols):
        return table(df[["Feature", "n", "slope", "gain_pct", *cols]].rename(columns=labels), formats)

    power = power[["dates", "slope", "single", "first_of_three"]].rename(columns={
        "dates":"Dates", "slope":"True slope", "single":"Single test", "first_of_three":"First of three"})
    calibration = calibration[["check", "dates", "lags", "level", "normal", "calibrated", "se"]].rename(
        columns={"check":"Check", "dates":"Dates", "lags":"Lags", "level":"Level", "normal":"Normal p",
                 "calibrated":"Calibrated p", "se":"Standard error"})
    rates = {k:"{:.2%}".format for k in ["Level", "Normal p", "Calibrated p", "Standard error"]}
    full = ["p_4w", "holm_4w", "holm_8w", "decision"]
    links = " ".join(f'<a href="{name}">{name}</a>' for name in
                     ["results.csv", "forecast_years.csv", "deciles.csv", "power.csv", "calibration.csv",
                      "RESEARCH_PROTOCOL_V2.md", "manifest.json"])
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NQ cash-session discovery · v2</title><style>{STYLE}</style>
<body><small>DISCOVERY ONLY &nbsp; / &nbsp; V2 &nbsp; / &nbsp; {escape(meta['digest'][:12])}</small>
<h1>Predicting the NQ cash-session return</h1>
<p><strong>{meta['tested']} of {meta['tests']} tests</strong> met the requirements.
{meta['nominal']} had a raw p-value at or below 0.05. After Holm correction,
{meta['corrected']} passed with four weekly lags and {data.holm_8w.le(.05).sum()} with eight.
Each test adds one ranked daily feature to recent NQ session history and weekday indicators.</p>
<aside>Selection uses these discovery results. All leads require independent evaluation.
The 2019–2021 futures direction check, 2022–2024 confirmation and final holdout remain closed.
Only Bitcoin uses 2019–2021 for discovery.</aside>
<h2>Provisional leads</h2>
<p>NQ is Nasdaq-100 futures, HG is copper and HE is lean hogs. Mean distance compares the close
with the mean of the preceding closes. Upper wick is the fraction of the candle range above both
open and close. Log return measures the change from an earlier close. All three are ranked within
each instrument's prior history.</p>
<p>A positive slope associates higher ranks with higher subsequent returns after adjusting for the baseline.
One slope unit corresponds to one trailing NQ session volatility unit per standard deviation of a uniform rank.
A positive mean squared error (MSE) reduction means smaller forecast errors on the same dates.
The annual models train on earlier years only. Sign years count matching annual slopes.
Better years count improvements in forecast error.</p>
{summary(chosen, ["folds","Sign years","Better years","holm_4w"])}
<h2>Annual forecast error reduction</h2>
{table(yearly, {year:"{:+.2f}%".format for year in yearly.columns[1:]})}
<p>The pooled reduction weights errors by their contribution to total squared error. A favorable slope can
coexist with worse forecasts. The feature window counts regular source dates.</p>
<h2>Ten lowest unadjusted p-values</h2>
{summary(data.head(10), full)}
<p>Holm covers all 357 tests. The review list additionally requires improvement, sign stability and
limited redundancy. It is capped at three and permits one feature per symbol. Selection uses raw p-values.</p>
<h2>Session audit</h2>
<p>{audit['status']['ok']:,} of {audit['sessions']:,} full days passed from June 2010 through December 2021.
The contract chosen from prior session volume matched the UTC daily feed on {audit['same_daily_id']:,} days.
Each accepted session covers 390 minutes from 09:30 to 16:00 New York time on a single contract.
Missing minutes can exclude volatile periods. The source is the previous weekday in UTC, including Friday
for Monday predictions. The original 20 futures end in 2018. ETFs are excluded.</p>
<h2>How often could a small effect be detected?</h2>
<p>5,000 synthetic panels per sample size. Each cell gives the fraction crossing a two-sided threshold.
The zero row measures false positives against 5% for one test and 1.67% for the first of three.
Thresholds use the calibrated reference from protocol amendment 1. The simulations simplify the
controls and missingness.</p>
{table(power, {"Single test":"{:.2%}".format, "First of three":"{:.2%}".format})}
<h2>How often do p-values flag nothing?</h2>
<p>Each row is the share of true-zero cases with a p-value at or below the level. Synthetic rows use
60,000 panels. Placebo rows pair each original-futures rank with NQ outcomes moved to other discovery
dates, which breaks any link while keeping real tails and persistence. Calibrated p-values are used for
all decisions. Normal p-values are shown for comparison.</p>
{table(calibration, rates)}
<details><summary>All registered tests and decisions</summary>{summary(data, full)}</details>
<h2>Local files</h2>{links}</body></html>"""
    (folder / "REPORT.html").write_text(body, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
