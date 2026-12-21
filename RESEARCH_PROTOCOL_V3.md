# V3 · Intraday NQ discovery

## Question and scope

Can the last completed 15-minute window in ES, YM or RTY improve the forecast of the next five minutes of NQ, given what NQ already tells us? The endpoint is a continuous, volatility-scaled return. There is no trading rule or profitability test.

Use June 7, 2010 through December 31, 2018 only. All selection, uncertainty and forecast comparisons in this study use discovery data. Reusing dates previously studied in V2 makes these exploratory estimates. Do not load later outcomes or proceed automatically to another period. V2 has already used some later dates through 2024. The 2025–2026 holdout stays sealed.

## What was selected before matching outcomes

The [power plan](V3_POWER_PLAN.md) specifies the audit, clocks, four design alternatives, null gate, common benchmark and 18-test budget. On 746 eligible 2016–2018 sessions with 2,000 draws per design, all horizons met the gate. The rule selected **5 minutes**. The table shows simulated rejection frequencies for the conditional ES return rank. The effect of 0.02 means a shift of 0.02 standardized noise units per standard deviation of the part of ES unexplained by the controls.

| Minutes | Null, lag 4 | Null, lag 8 | Both checks at 0.02 | Both at 0.02 with first Holm cutoff |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 4.10% | 3.90% | 99.55% | 88.80% |
| 15 | 4.90% | 4.85% | 72.90% | 30.30% |
| 30 | 6.15% | 5.85% | 44.55% | 10.80% |
| 60 | 5.25% | 5.35% | 25.10% | 3.75% |

These compare equal hypothetical effects under resampled day profiles. They do not estimate the true effect, the chance of passing all discovery gates or the power for a daily signal repeated 72 times. The horizon, analysis code, power outputs and input identities are fixed in `v3_discovery.lock.json` before testing. A local hash record enables reproducibility without independently attesting to its creation time.

## Observations

- Use the prior scheduled full session's highest-volume complete valid quarterly contract per market. Keep one contract per market throughout each day. Require a complete 390-minute 09:30–16:00 New York session and passing data quality. This retrospective screen can select against interrupted or illiquid days. It cannot be known at the forecast time and must never be used as a predictor.
- At each five-minute cutoff T from 10:00 through 15:55 New York time, use the minutes in [T−20, T−5) and predict the NQ log return from the open at T to the close of the minute starting at T+4. For example, the first observation uses 09:40–09:54 and predicts 10:00–10:04 inclusive. The five-minute gap is assumed sufficient for data delivery. Store UTC timestamps with exchange-local scheduling across daylight saving changes.
- Divide the target by its trailing same-slot RMS. For each symbol rank the 15-minute log close/open, log high/low, total volume, upper wick/range and lower wick/range. A flat window has undefined wick fractions. Each transformation uses its own last 60 valid observations among the prior 90 scheduled full sessions at that slot. Give ties half weight, center the rank at 0.5 and multiply by √12. Do not fill missing values. Compute each history before matching across instruments.
- Use the five NQ ranks, log of the trailing NQ target scale, all 72 slot indicators (including the intercept in their span), and Tuesday through Friday indicators as the baseline. Add one variable at a time for ES, YM and RTY. Each provides the five ranks and the absolute difference in source and NQ return ranks divided by √12, in percentile fractions. Disagreement measures magnitude, so its slope predicts signed NQ returns conditional on that magnitude.

## Estimation and error control

Use identical finite rows in the baseline and extended regressions for each test. Require positive scale, at least 250 distinct sessions, at least 25 distinct sessions per weekday and at least 100 sessions per slot. Require full rank and positive finite standard errors. Keep unsupported entries with p = 1 for correction. Report ordinary least squares (OLS) slopes in target units per predictor unit. Also report the slope times the RMS of the predictor after linear projection on the baseline, in units of trailing NQ target RMS. This measure quantifies the size of the incremental association, without any inference about costs.

Use two-sided weekly score-based Bartlett HAC uncertainty with the V2 approximate fixed-bandwidth reference, counting every Monday-based calendar week from first to last and giving gaps zero scores. The four-lag 95% interval is pointwise. Repeat with eight lags for sensitivity. Separately apply Holm to all 18 p-values at each bandwidth. Label a result corrected only if both adjusted p-values are ≤ 0.05. Within-day scores remain together, including overlapping predictor windows. Calibration on a single simulated design does not ensure exact false-positive control in these markets.

For a diagnostic pointwise 95% interval, resample centered weekly slope influences in circular four-week blocks, trimming to the original length. Use 9,999 draws with NumPy default_rng seed 310841, reset per series. Each influence is the sum of residualized predictor times extended regression residual for that week divided by total residualized predictor sum of squares. Add the resampled sum to the estimated slope and take the 2.5% and 97.5% quantiles. This linear approximation has no selection role.

## Forecast and lead rules

Refit both OLS models on all earlier calendar years, then evaluate one year at a time on the same eligible rows. Require 200 distinct prior sessions, 30 evaluation sessions and full-rank training. History for each feature and scale still rolls forward at each cutoff. The evaluation year's own descriptive slope has no role in its forecasts. Record training and evaluation counts, slopes and sums of squared errors (SSE). Count a missing evaluation slope as no sign agreement. Pool the gains as 100 × (1 − total extended SSE / total baseline SSE). A positive number means lower squared forecast error.

A test clears the exploratory screen only with both raw p-values ≤ 0.05, strictly positive pooled gain, at least two eligible evaluation years and agreement with the full-sample slope sign in at least two thirds of those years. Among passing tests keep at most one per source by highest pooled gain, breaking exact ties in registry order (return, range, volume, upper wick, lower wick, disagreement). No replacements if none pass. Report the corrected flag independently. A lead remains exploratory even if it passes both corrections. The short RTY history can support estimation while providing too little training history to advance.

Record the full registry and all eligible annual folds. Stop at discovery regardless of the result. No new horizons, parameter searches, directional retests or post-2018 evaluations form part of this run.
