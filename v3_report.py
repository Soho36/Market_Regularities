"""Self-contained V3 discovery report. Decisions come from the frozen analysis."""

from html import escape
from pathlib import Path

import pandas as pd

from v2_report import STYLE, table


CSS = STYLE + """
body{padding-top:26px} h1{font-size:clamp(28px,4vw,40px);margin:14px 0}
nav{margin:1.4em 0;line-height:2} section{margin-top:2.5rem;scroll-margin-top:1rem}
h2{margin:.5em 0} h3{margin:1.6em 0 .4em} p{max-width:92ch}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:22px 0}
.lead{padding:18px 22px;background:#f4f8fa;margin:20px 0;break-inside:avoid}
.lead h2{margin-top:0}.lead p:last-child{margin-bottom:0}
.gain{display:grid;grid-template-columns:3em 1fr 6em;gap:6px 12px;max-width:760px;
align-items:center;font-variant-numeric:tabular-nums;font-size:14px}
.gain div{position:relative;height:16px;background:linear-gradient(to right,#eaeef0 50%,#e0ebeb 50%)}
.gain div:after{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #53697c}
.gain i{display:block;position:absolute;top:2px;height:12px;background:#087063}
.gain i.loss{background:#b4492a}.gain span{text-align:right}
.metrics span{background:#edf5f5;padding:12px 16px;font-size:14px}
.metrics b{display:block;color:#08665c;font-size:28px;font-variant-numeric:tabular-nums}
.power{display:grid;grid-template-columns:5em 1fr 6em;align-items:center;gap:12px;
font-variant-numeric:tabular-nums;max-width:840px;margin:1.4em 0}
.power span{text-align:right}.power div{height:16px;background:#e8eff4;border-radius:3px}
.power i{display:block;height:100%;background:#557388}.power i.chosen{background:#087063}
footer{margin-top:2em;padding:1.2em 0;border-top:1px solid #dce5ec;line-height:2}
@media print{body{padding:10px}.metrics b{font-size:18px}nav,footer{display:none}
.power,.metrics{break-inside:avoid;print-color-adjust:exact}h2,h3{break-after:avoid}}
"""

FEATURES = {"ret": "Return", "range": "Range", "volume": "Volume",
            "upper": "Upper wick", "lower": "Lower wick", "disagreement": "Disagreement"}
COUNT = "{:,.0f}".format
GAIN = "{:+.4f}%".format
SIGNED = "{:+.5f}".format
RATE = "{:.2%}".format
PROB = "{:.4g}".format


def names(frame):
    return frame.symbol + " · " + frame.feature.map(FEATURES)


def power_section(power):
    single = power[power.family.eq(1)]
    null = single[single.effect.eq(0)].set_index("horizon").sort_index()
    sensitivity = power[power.effect.eq(.02)].pivot(index="horizon", columns="family", values="joint")
    bars = "".join(
        f'<b>{h} min</b><div><i class="{"chosen" if h == 5 else ""}" '
        f'style="width:{rate:.2%}"></i></div><span>{rate:.2%}</span>'
        for h, rate in sensitivity[1].items())
    stats = pd.DataFrame({
        "Minutes": null.index, "Days": null.days, "Rows": null.rows, "ES lag 1": null.source_ac1,
        "NQ lag 1": null.target_ac1, "Equivalent N": null.equivalent_n, "Null 4w": null.lag4,
        "Null 8w": null.lag8, "Power": sensitivity[1], "First of 18": sensitivity[18]})
    formats = {"Rows": COUNT, "Equivalent N": COUNT, "ES lag 1": SIGNED, "NQ lag 1": SIGNED,
               **dict.fromkeys(["Null 4w", "Null 8w", "Power", "First of 18"], RATE)}
    return f"""<section id="power"><small>DESIGN SIMULATION &nbsp; / &nbsp; 2016–2018</small>
<h2>Why five minutes?</h2>
<p>Before testing the real relationships, we simulated the same small effect at each horizon.
One standard deviation of ES return rank left unexplained by the baseline shifts the simulated
NQ outcome by 0.02 standard deviations of noise. The bars show how often both weekly uncertainty
checks detected it at the 5% level in {int(null.reps.iloc[0]):,} trials per horizon.</p>
<div class="power">{bars}</div>
{table(stats, formats)}
<p>Each horizon had to keep both individual rejection rates under the null at or below 6.5%.
Five minutes had the highest qualifying power. The last column requires both checks to pass
the stricter first Holm threshold of 0.05 ÷ 18. Neither power estimate includes the forecast screen.</p>
<p>Lag 1 measures correlation between adjacent observations within a day, separately for ES
return ranks and scaled NQ outcomes. We resampled whole NQ profiles in blocks of 20 sessions
independently of the predictors. Equivalent N is the reciprocal of the simulated null slope variance.
It can exceed the row count when the simulated dependence reduces that variance.
This estimate applies only to the ES benchmark. Real effects may vary with the horizon.</p></section>"""


def annual_section(data, annual):
    if annual.empty:
        return "<p>No annual forecast met the training and evaluation requirements.</p>"
    yearly = annual.assign(Feature=names(annual)).pivot(index="Feature", columns="year", values="gain_pct")
    yearly = yearly.reindex(data.Feature).rename_axis(columns=None)
    return table(yearly.reset_index(), dict.fromkeys(yearly.columns, GAIN))


def lead_details(data, annual):
    """Display the frozen decisions and the year-by-year size of the forecast changes."""
    panels = []
    for row in data[data.lead].itertuples():
        folds = annual[(annual.symbol == row.symbol) & (annual.feature == row.feature)].sort_values("year")
        maximum = folds.gain_pct.abs().max()
        bars = []
        for year, value in zip(folds.year, folds.gain_pct):
            width = 50 * abs(value) / maximum
            start = 50 - width if value < 0 else 50
            color = "loss" if value < 0 else "win"
            bars.append(f'<b>{year}</b><div><i class="{color}" '
                        f'style="left:{start:.3f}%;width:{width:.3f}%"></i></div>'
                        f'<span>{GAIN(value)}</span>')
        direction = "lower" if row.effect < 0 else "higher"
        worse = ", ".join(folds.loc[folds.gain_pct.lt(0), "year"].astype(str))
        caveat = f" The added predictor increased error in {worse}." if worse else ""
        panels.append(f"""<article class="lead">
<h2>{escape(row.Feature)} · How much did forecasts improve?</h2>
<p>With the NQ baseline held fixed, the predicted five-minute NQ return was
<strong>{direction} by {abs(row.effect):.3%} of its trailing root mean square</strong>
for each standard deviation increase in the part of this feature unexplained by the baseline.
The two Holm-adjusted p-values are {PROB(row.holm_4w)} and {PROB(row.holm_8w)}.</p>
<p>Across {int(folds.evaluated.sum()):,} forecasts the model reduced total squared error by
<strong>{row.gain_pct:.5f}%</strong>. The annual slope matched the discovery sign in
{row.agree} of {len(folds)} years. Forecasts improved in {folds.gain_pct.gt(0).sum()} of
{len(folds)} years.{caveat}</p>
<div class="gain">{"".join(bars)}</div>
<p>Bars to the right of zero mean smaller forecast errors. Percentages describe changes in
squared error. They do not measure market returns or win rates.</p></article>""")
    return "".join(panels)


def render(folder: Path) -> str:
    data = pd.read_csv(folder / "results.csv")
    annual = pd.read_csv(folder / "annual.csv")
    power = pd.read_csv(folder / "power.csv")
    coverage = pd.read_csv(folder / "coverage.csv").rename(columns={
        "symbol": "Market", "first": "First accepted", "last": "Last accepted",
        "accepted": "Accepted days", "matched": "Matched to NQ", "rolls": "Rolls"})
    data["Feature"] = names(data)
    if len(data) != 18 or data.Feature.isna().any() or not data.Feature.is_unique:
        raise ValueError("Expected the complete V3 discovery family")
    ok = data.status.eq("ok")
    leads = data.loc[data.lead, "Feature"]
    evaluated = data.loc[data.folds.gt(0), "gain_pct"]
    lead_text = ("The exploratory screen selected " + escape(", ".join(leads)) + "."
                 if len(leads) else "No feature advanced from the exploratory screen.")
    metrics = "".join(f"<span><b>{value}</b>{label}</span>" for value, label in [
        (f"{ok.sum()} / 18", "Eligible tests"), (data.corrected.sum(), "Passed both Holm checks"),
        (data.screen.sum(), "Passed the screen"), (len(leads), "Exploratory leads")])

    decisions = pd.DataFrame({
        "Feature": data.Feature, "Days": data.days, "Rows": data.rows, "Effect": data.effect,
        "Forecast gain": data.gain_pct, "Sign matches": [
            f"{r.agree:.0f} / {r.folds:.0f}" if r.folds > 0 else "—" for r in data.itertuples()],
        "Holm": data.corrected.map({True: "Pass", False: "—"}),
        "Screen": data.screen.map({True: "Pass", False: "—"}),
        "Lead": data.lead.map({True: "Yes", False: "—"}).where(ok, data.status)})
    probability = data[["Feature", "p_4w", "p_8w", "holm_4w", "holm_8w"]].copy()
    probability.columns = ["Feature", "Raw p 4w", "Raw p 8w", "Holm 4w", "Holm 8w"]
    estimates = data[["Feature", "slope", "sd_unique", "lo", "hi", "boot_lo", "boot_hi"]].copy()
    estimates.columns = ["Feature", "Slope", "Unique SD", "4w low", "4w high", "Block low", "Block high"]
    links = " ".join(f'<a href="{name}">{name}</a>' for name in [
        "results.csv", "annual.csv", "coverage.csv", "power.csv", "RESEARCH_PROTOCOL_V3.md",
        "V3_POWER_PLAN.md", "v3_discovery.lock.json"] if (folder / name).is_file())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NQ five-minute discovery · V3</title><style>{CSS}</style></head>
<body><header><small>V3 &nbsp; / &nbsp; DISCOVERY ONLY &nbsp; / &nbsp; 7 JUN 2010 – 31 DEC 2018</small>
<h1>Can other index futures help predict NQ?</h1>
<p>Each test adds one feature from S&amp;P 500 (ES), Dow (YM) or Russell 2000 (RTY) futures
to a baseline forecast of the next five minutes in Nasdaq-100 futures (NQ).</p>
<div class="metrics">{metrics}</div>
<aside><strong>{lead_text}</strong> All annual checks use dates inside discovery.
V3 leaves 2019 onward unevaluated. The 2025–2026 holdout remains sealed.
These estimates cannot establish trading profitability.</aside>
<nav><a href="#tests">Results</a><a href="#years">Annual forecasts</a>
<a href="#inference">Uncertainty</a><a href="#power">Power</a><a href="#audit">Data quality</a></nav></header>
{lead_details(data, annual)}
<section id="tests"><h2>All 18 registered tests</h2>
<p>Effect measures the change in predicted NQ return, in units of its trailing root mean square,
for one standard deviation of the added feature after removing the baseline.
Positive forecast gain means smaller squared errors. Sign matches count evaluation years
whose estimated slope has the same sign as the full discovery slope.</p>
{table(decisions, {"Days": COUNT, "Rows": COUNT, "Effect": SIGNED, "Forecast gain": GAIN})}
<p>The Holm column requires both adjusted p-values to be at most 0.05.
The separate exploratory screen requires both raw p-values at most 0.05, positive pooled gain,
at least two evaluation years and matching slope signs in at least two thirds of them.
Only the highest pooled gain among passing features per market can advance.</p></section>
<section id="years"><h2>Annual forecast gain</h2>
<p><strong>{evaluated.gt(0).sum()} of {len(evaluated)} features with annual forecasts</strong>
reduced pooled squared error. Both models train on earlier years and forecast identical rows.
Each fold needs 200 training days and 30 evaluation days. Each cell gives the percentage
reduction in squared error for that year. The pooled figure compares total squared errors across
all evaluated years. A dash means no eligible forecast.</p>
{annual_section(data, annual)}</section>
<section id="inference"><h2>Uncertainty in the added slope</h2>
<p>The two-sided tests aggregate regression scores by calendar week. The two estimates allow
dependence through four and eight weekly lags. Each Holm adjustment covers the full family
of 18 tests, assigning unsupported tests a p-value of one for adjustment.</p>
{table(probability, dict.fromkeys(probability.columns[1:], PROB))}
<h3>Individual 95% slope intervals</h3>
<p>The slope is per unit of the model feature. Multiplying it by the unique standard deviation
gives the effect in the first table. The first interval uses four weekly lags.
The second uses 9,999 resamples of weekly slope influences in four-week blocks as a sensitivity check.
Both are unadjusted.</p>
{table(estimates, dict.fromkeys(estimates.columns[1:], SIGNED))}</section>
{power_section(power)}
<section id="audit"><h2>Coverage and timing</h2>
{table(coverage, {"Accepted days": COUNT, "Matched to NQ": COUNT})}
<p>Overlap counts precede the history requirements. The most active eligible contract from the
previous scheduled full session supplies all 390 minutes of the current session. Requiring complete
sessions retrospectively can exclude interruptions. RTY had too few prior sessions after warm-up
to make an annual forecast in this period. Its estimates cannot advance under the screen.</p>
<p>The 72 forecasts run from 10:00 through 15:55 New York time. For the 10:00 forecast,
the feature window runs from 09:40 up to 09:55, followed by a five-minute gap.
The target measures the log return from the 10:00 open to the close of the 10:04 minute.
The buffer assumes timely availability. Adjacent forecasts share predictor minutes.</p>
<p>Ranks and NQ return scales use the last 60 valid observations at the same clock time within
90 prior scheduled full sessions. The baseline uses NQ ranks for return, high–low log range,
volume and both wick fractions, plus log return scale, weekday and time of day.
The model centers percentile fractions at 0.5 and multiplies them by √12. Disagreement measures
the absolute gap between the original external and NQ return percentile fractions.</p></section>
<footer>{links}</footer></body></html>"""
