"""Render the signed-off local result from the saved confirmation artifacts only."""

from html import escape
import json

import pandas as pd

from confirmation_v2 import ROOT, PROTOCOL, LOCK, verify_lock, read_saved
from v2_report import STYLE, table


def render():
    folder = read_saved(ROOT / "confirmation-2022-2024", verify_lock())
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    row = pd.read_csv(folder / "results.csv").iloc[0]
    label = {"failed": "Copper failed confirmation", "confirmed": "Copper passed confirmation",
             "inconclusive": "Copper confirmation was inconclusive"}[row.decision]
    links = " ".join(f'<a href="{name}">{name}</a>' for name in
                     ("results.csv", "forecast_years.csv", "audit.csv", PROTOCOL, LOCK.name, "manifest.json"))
    analysis = ""
    if "slope" in row:
        years = pd.read_csv(folder / "forecast_years.csv")
        intervals = "".join(
            f'<tr><td>{lag} weekly lags</td><td>{row[f"lo_{lag}w"]:+.5f} to '
            f'{row[f"hi_{lag}w"]:+.5f}</td><td>{row[f"p_{lag}w"]:.5f}</td>'
            f'<td>{"Pass" if row[f"p_{lag}w"] <= .05 else "Fail"}</td></tr>' for lag in (4, 8))
        chart = ""
        for yr in years.itertuples():
            width = min(50, abs(yr.gain_pct)*50)
            left = 50 if yr.gain_pct >= 0 else 50-width
            color = "#09796a" if yr.gain_pct > 0 else "#bf5925"
            chart += f"""<div class="bar"><b>{yr.year}</b><div class="scale"><div
            style="margin-left:{left}%;width:{width}%;height:100%;background:{color}"></div></div>
            <b>{yr.gain_pct:+.3f}%</b></div>"""
        annual = years[["year","training","evaluated","trained_slope","annual_slope","baseline_sse",
                        "extended_sse","gain_pct"]].copy()
        annual.columns = ["Year","Training","Evaluated","Training slope","Year slope","Baseline SSE",
                          "With copper SSE","Gain"]
        analysis = f"""
        <p>Adding copper reduced pooled mean squared forecast error by <strong>{row.gain_pct:.3f}%</strong>.
        The estimated conditional slope was <strong>{row.slope:+.5f}</strong>.
        Both lag settings had to meet the 5% threshold. The four-lag setting was primary.</p>
        <h2>Uncertainty around the copper slope</h2>
        <table><thead><tr><th>Variance estimate</th><th>95% interval</th><th>Two-sided p</th>
        <th>5% rule</th></tr></thead><tbody>{intervals}</tbody></table>
        <p>One candidate survived, so Holm leaves each p-value unchanged. The two lag settings
        estimate uncertainty for the same coefficient. The slope is measured in units of trailing
        NQ session volatility per one uniform-rank standard deviation.</p>
        <h2>Annual reduction in forecast error</h2>
        {chart}
        <p>Zero is centered. The scale spans −1% to +1%. Positive values indicate smaller errors.
        Each January both models were fitted to the same earlier dates only.</p>
        {table(annual, {"Training slope":"{:+.4f}".format,"Year slope":"{:+.4f}".format,
                       "Baseline SSE":"{:.3f}".format,"With copper SSE":"{:.3f}".format,"Gain":"{:+.3f}%".format})}
        <p>SSE is the sum of squared forecast errors. Pooled gain compares the totals across all
        eligible dates. The gain measures forecasting accuracy and says nothing about trading returns.</p>"""
    status = ", ".join(f"{escape(k.replace('_',' '))} {v}" for k, v in meta["status"].items())
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{label} · 2022–2024</title><style>{STYLE}
    .bar{{display:grid;grid-template-columns:55px 1fr 85px;gap:12px;max-width:680px;
    align-items:center;margin:10px 0;font-variant-numeric:tabular-nums}}
    .scale{{height:20px;background:linear-gradient(to right,#edf3f6 49.8%,#98adba 50%,#edf3f6 50.2%)}}
    code{{overflow-wrap:anywhere}}</style>
    <body><small>V2 &nbsp; / &nbsp; CONFIRMATION &nbsp; / &nbsp; 2022–2024</small>
    <h1>{label}</h1>
    <p>Does a higher previous-weekday copper upper wick rank improve forecasts of the Nasdaq-100
    futures return from 09:30 to 16:00 New York time? The baseline includes weekday effects and
    prior NQ session behavior. The extended model adds this one predictor.</p>
    <aside>Confirmation required sufficient coverage, a positive slope, lower pooled squared forecast
    error and calibrated p-values at or below 0.05 with both four and eight weekly lags.
    The final period remains sealed.</aside>
    {analysis}
    <h2>Coverage and reproducibility</h2>
    <p>Of {meta['scheduled']} scheduled full sessions, {meta['status']['ok']} passed the session audit
    ({status}). After checking prior controls and eligible copper dates, {meta['matched']} matched dates remained.
    Quality exclusions and missing trades can affect the sample.</p>
    <p>Protocol frozen {escape(meta['freeze']['frozen_at_utc'])}. Evaluation started {escape(meta['started'])}.
    Protocol SHA-256 <code>{meta['freeze']['files'][PROTOCOL]}</code>.</p>
    <p>{links}</p></body></html>"""
    (folder / "REPORT.html").write_text(html, encoding="utf-8")
    return folder


if __name__ == "__main__":
    render()
