"""Render the offline V4 report from completed aggregate tables only."""

import json
from pathlib import Path

import pandas as pd

from v2_report import STYLE, table


CSS = STYLE + """
body{font-variant-numeric:tabular-nums;padding-top:26px}
h1{font-size:clamp(28px,4vw,40px);margin:14px 0;max-width:28em}
h2{margin:.5em 0} h3{margin:1.6em 0 .4em} p{max-width:90ch}
nav,footer{margin:1.5em 0;line-height:2;overflow-wrap:anywhere}
footer,section{border-top:1px solid #dce5ec;padding-top:1em}
section{margin-top:2rem;scroll-margin-top:1rem}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:10px;margin:20px 0}
.metrics span{background:#edf5f5;padding:12px 16px;font-size:14px}
.metrics b{display:block;color:#08665c;font-size:26px}
aside.pass{background:#edf5f5;border-color:#087063}
.annual{display:grid;grid-template-columns:3em 1fr 6em;gap:8px;align-items:center;
max-width:850px;font-size:14px;margin:1.3em 0}
.annual div{position:relative;height:19px;background:#edf2f5}
.annual div:after{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #53697c}
.annual i{position:absolute;top:3px;height:13px;background:#087063}
.annual i.loss{background:#ae4a2d}.annual span{text-align:right}
@media print{body{padding:10px}nav,footer{display:none}h2,h3{break-after:avoid}
.metrics b{font-size:18px}.metrics,.annual,table{break-inside:avoid;print-color-adjust:exact}}
"""

NUMBER = "{:,.0f}".format
RATE = "{:.2%}".format
SCORE = "{:.6f}".format
GAIN = "{:+.4f}%".format
TICKS = "{:,.1f}".format


def _decision(s):
    checks = [
        ("NQ beats the time-slot benchmark overall", SCORE(s["brier_nq"]) + " vs "
         + SCORE(s["brier_climate"]), s["brier_nq"] < s["brier_climate"]),
        ("Pooled forecast gain of at least 1%", GAIN(s["gain_pct"]), s["gain_pct"] >= 1),
        ("Positive gain in at least five years", f'{s["positive_years"]} / 7', s["positive_years"] >= 5),
        ("Positive 95% lower bound with 4-week blocks", GAIN(s["lower4_pct"]), s["lower4_pct"] > 0),
        ("Positive 95% lower bound with 8-week blocks", GAIN(s["lower8_pct"]), s["lower8_pct"] > 0),
    ]
    rows = [(rule, value, "Met" if passed else "Missed") for rule, value, passed in checks]
    return table(pd.DataFrame(rows, columns=["Registered requirement", "Observed", "Result"]))


def _annual(data):
    scale = max(data.gain_pct.abs().max(), 1e-12)
    bars = []
    for r in data.itertuples():
        width = 50 * abs(r.gain_pct) / scale
        left = 50 - width if r.gain_pct < 0 else 50
        style = "loss" if r.gain_pct < 0 else "win"
        bars.append(f'<b>{int(r.year)}</b><div><i class="{style}" '
                    f'style="left:{left:.4f}%;width:{width:.4f}%"></i></div>'
                    f'<span>{GAIN(r.gain_pct)}</span>')
    values = data[["year", "train_days", "days", "rows", "event_rate", "median_ticks", "floor_rate",
                   "brier_climate", "brier_nq", "brier_joint", "gain_pct"]].copy()
    values.columns = ["Year", "Train days", "Test days", "Forecasts", "Hit rate", "Median ticks",
                      "At floor", "Slot rate Brier", "NQ Brier", "Joint Brier", "Gain"]
    formats = {"Train days": NUMBER, "Test days": NUMBER, "Forecasts": NUMBER, "Hit rate": RATE,
               "Median ticks": TICKS, "At floor": RATE, "Gain": GAIN,
               "Slot rate Brier": SCORE, "NQ Brier": SCORE, "Joint Brier": SCORE}
    return f'<div class="annual">{"".join(bars)}</div>' + table(values, formats)


def _calibration(data):
    values = data[["model", "bin", "rows", "mean_probability", "event_rate"]].copy()
    values["gap"] = 100 * (values.event_rate - values.mean_probability)
    values.columns = ["Model", "Forecast bin", "Forecasts", "Mean forecast", "Observed", "Gap (pp)"]
    return table(values, {"Forecasts": NUMBER, "Mean forecast": RATE, "Observed": RATE,
                          "Gap (pp)": "{:+.2f}".format})


def _power(data):
    values = data[["horizon", "scenario", "reps", "median_ticks", "floor_rate",
                   "mean_gain_pct", "detect_rate", "advance_rate"]].copy()
    values["scenario"] = values.scenario.str.capitalize()
    values.columns = ["Minutes", "Scenario", "Trials", "Median ticks", "At floor",
                      "Mean gain", "Detected", "Advanced"]
    return table(values, {"Trials": NUMBER, "Median ticks": TICKS, "At floor": RATE,
                          "Mean gain": GAIN, "Detected": RATE, "Advanced": RATE})


def render(folder: Path) -> str:
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    annual = pd.read_csv(folder / "annual.csv").sort_values("year")
    calibration = pd.read_csv(folder / "calibration.csv")
    power = pd.read_csv(folder / "v4_power.csv", keep_default_na=False)
    if annual.year.tolist() != list(range(2012, 2019)):
        raise ValueError("Expected seven V4 discovery forecast years, 2012 through 2018")
    horizon = int(s["horizon"])
    if s["advance"]:
        decision = "The joint model passed the discovery screen."
    elif s["lower4_pct"] > 0 and s["lower8_pct"] > 0:
        decision = "The gain passed both statistical checks but missed the full discovery screen."
    else:
        decision = "The study found insufficient evidence of an incremental gain."
    direction = "reduced" if s["gain_pct"] >= 0 else "increased"
    metrics = "".join(f"<span><b>{value}</b>{label}</span>" for value, label in [
        (GAIN(s["gain_pct"]), "Pooled forecast gain"), (f'{s["positive_years"]} / 7', "Years improved"),
        (NUMBER(s["rows"]), "Matched forecasts"), (RATE(s["event_rate"]), "Threshold reached")])
    links = " ".join(f'<a href="{name}">{name}</a>' for name in [
        "RESEARCH_PROTOCOL_V4.md", "V4_POWER_PLAN.md", "summary.json", "annual.csv",
        "calibration.csv", "coverage.csv", "v4_power.csv", "v4_discovery.lock.json"]
                     if (folder / name).is_file())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NQ movement probabilities · V4 discovery</title><style>{CSS}</style></head>
<body><header><small>V4 &nbsp; / &nbsp; INTRADAY DISCOVERY &nbsp; / &nbsp; 2010–2018</small>
<h1>Can ES and YM improve forecasts of a large NQ move?</h1>
<p>At each forecast time the model estimates the probability that Nasdaq-100 futures (NQ)
will move at least a specified distance from the opening price in either direction within
{horizon} minutes. We tested the combined contribution of S&amp;P 500 (ES) and Dow (YM) futures.</p>
<div class="metrics">{metrics}</div>
<aside class="{"pass" if s["advance"] else "hold"}"><strong>{decision}</strong>
Adding ES and YM {direction} mean squared probability error by {abs(s["gain_pct"]):.4f}%
across {s["days"]:,} forecast days. A change in this score does not measure trading returns.</aside>
<nav><a href="#decision">Decision</a><a href="#years">Annual results</a>
<a href="#calibration">Calibration</a><a href="#power">Power</a><a href="#method">Method</a></nav></header>
<section id="decision"><h2>One registered comparison</h2>
<p>The Brier score averages the squared difference between each forecast probability and the
outcome, coded as 1 for a hit and 0 for a miss. Lower scores are better. The historical event
frequency for the same time slot scored <strong>{SCORE(s["brier_climate"])}</strong>.
The NQ model scored <strong>{SCORE(s["brier_nq"])}</strong> and the joint model scored
<strong>{SCORE(s["brier_joint"])}</strong>.</p>
<p>Forecast gain is the percentage reduction in Brier score from NQ alone to the joint model.
Both models forecast identical windows. The pooled score weights every forecast equally.</p>
{_decision(s)}
<p>For each block length, 9,999 resamples keep nearby weeks together to allow for dependence.
The one-sided 95% lower bounds measure uncertainty in the pooled forecast gain.
Both must exceed zero. The 1% requirement applies to the observed gain.</p></section>
<section id="years"><h2>Annual forecast gain</h2>
<p>Each model trained on earlier calendar years only. Bars to the right of zero show lower
error after adding ES and YM. Bars to the left show higher error.</p>
{_annual(annual)}</section>
<section id="calibration"><h2>Did the predicted probabilities match observed frequencies?</h2>
<p>Within each probability bin the gap is the observed hit rate minus the mean forecast
in percentage points. A positive gap means the event occurred more often than predicted.
Sparse bins can have large gaps by chance.</p>
{_calibration(calibration)}</section>
<section id="power"><small>SYNTHETIC DESIGN STUDY</small><h2>Power across forecast horizons</h2>
<p>The scenarios assume an ideal model could cut squared error by 0% (null), 0.5% (half),
1% (minimum) or 2% (double). Estimating the extra signal can reduce that gain.
Detection requires both lower bounds above zero. Advancement requires every registered check.</p>
{_power(power)}</section>
<section id="method"><h2>What counts as a large move?</h2>
<p>The threshold uses the median percentage distance reached from the opening price in the
previous 60 eligible windows at the same clock time. We translate that into ticks using
the last available price and round up, with a minimum of 20 ticks (5 NQ points).
The median forecast threshold was <strong>{TICKS(s["median_ticks"])} ticks</strong>.
It equaled the minimum in {RATE(s["floor_rate"])} of forecasts.</p>
<p>Forecast inputs stop five minutes before each target window. A hit requires the high or low
to reach the threshold relative to the window open. The opening price enters only the outcome.
This event leaves direction, entry and exit decisions, and execution costs unresolved.</p>
<h3>Forecasts and horizon selection</h3>
<p>Both models use ridge logistic regression. The baseline uses time of day, weekday, threshold
size, NQ volatility, range, absolute return and volume. The joint model adds ES and YM
measurements and their return differences from NQ. The time-slot benchmark uses each
slot’s historical event frequency in the training years.</p>
<p>Before historical discovery, the synthetic study excluded horizons if more than half
the windows used the 20-tick floor, null detection exceeded 6.5%, or detection at the
minimum effect fell below 80%. Selection favored the longest qualifying window within
two percentage points of the best qualifying half-effect detection rate.
The simulations assume a known baseline and simplified signals. Their rates depend on
these choices. Only the {horizon}-minute horizon was used for historical forecasts.</p>
<p>The study uses complete sessions, so it can exclude interrupted markets. The 2012–2018
annual forecasts are part of discovery. V4 evaluated no observations from 2019 onward and
the 2025–2026 holdout remains sealed.</p></section>
<footer>Protocol commit <code>{s["protocol_commit"]}</code><br>{links}</footer></body></html>"""
