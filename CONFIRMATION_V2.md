# V2 confirmation · copper and the NQ cash session

## Decision fixed before accessing 2022–2024 outcomes

One positive-slope candidate survived the [2019–2021 direction check](DIRECTION_CHECK_V2.md). Test only `v2/GLBX.MDP3/HG.v.0/upper_wick/1`. Its discovery slope was +0.09766 and its direction slope +0.09521. The direction gain was concentrated in 2021. These facts motivate reporting each year. They do not select a regime, weighting or new rule. No replacement candidate, lag search, alternate target, intraday split or tuning is allowed.

Use NQ target dates from 2022-01-01 inclusive through 2025-01-01 exclusive. January 2025 through November 2026 stays sealed regardless of the result. Do not generate any holdout predictions, features, aggregates or performance statistics.

## Data and timing

- Require the reviewed discovery decisions, pre-2022 sessions, all three historical sets of matches, direction rules and sole positive copper survivor. Verify these by content. The original runs are discovery 2cf249f04ad9, sessions 18fdd965d177 and direction adcb649e56da. Reproductions with identical observations and decisions may use other paths.
- Extend the original NQ.FUT minute archive only through December 2024. Use the same full Nasdaq sessions, 09:30 inclusive through 16:00 exclusive in New York. Select the most active complete valid quarterly outright from the preceding scheduled full session, breaking ties by ascending symbol. Require available quality and 390 valid, distinct minutes on the chosen contract. Keep failed dates as gaps. Use no current volume for selection. Verify the entire prior session history against the frozen archive.
- Observe the immediately preceding UTC weekday, including Friday for Monday. No fallback for invalid, shortened, missing, switched or nonregular copper dates. Require availability at the next UTC midnight plus one hour strictly before prediction. Use the upper wick fraction (high minus the larger of open and close) divided by the positive range. Apply the same switch protections and rank against the most recent 252 valid observations within the previous 504 scheduled regular slots, using half credit for ties. Center at 0.5 and multiply by the square root of 12. Compute the rolling rank before NQ alignment. Require exact agreement on the prior 2,392 paired dates.
- The response is the session log close/open return divided by the root mean square of the latest 20 accepted session returns within the preceding 30 full slots. Use the unchanged [v2 controls](RESEARCH_PROTOCOL_V2.md), including four weekday indicators, an intercept, the prior return, prior five-session mean and prior log range normalized by that scale, prior signed body over range, and log scale. Require five consecutive usable prior full sessions. Quality checks are retrospective. Missing sessions can select against large moves.

## Analysis and pass criteria

Fit the same two least-squares models on matched dates. Only the extended model includes copper. Estimate the conditional slope and its uncertainty solely on the 2022–2024 window. Use weekly Bartlett score covariance with missing weeks set to zero, the same finite-sample correction and amendment 1 calibrated two-sided p-values and 95% intervals. Four weekly lags are primary and eight are the required sensitivity check. Holm over the single surviving hypothesis leaves its p-value unchanged. Require both analyses to pass. Dependence and calibration uncertainty remain.

Refit both forecasting models each January using all earlier matched observations starting in 2011. Include earlier confirmation years in later fits. Require 200 training dates, full training rank and 30 evaluation dates per eligible year. Report annual fitted slopes, error sums and gains. The pooled percentage reduction is 100 × (1 − total extended squared error / total baseline squared error). No individual year decides the result.

1. Insufficient support, a singular model, invalid uncertainty, undefined gain or fewer than two evaluable years yields an inconclusive outcome. Support requires at least 250 matched dates and 25 for each weekday.
2. Confirmation requires a strictly positive slope, a strictly positive pooled reduction and both calibrated p-values ≤ 0.05, evaluated at full precision.
3. Otherwise the candidate fails confirmation and the v2 search ends without substitution. Failure does not establish a zero effect. Only confirmation would justify considering a separate final evaluation later.

## Power and execution

The prior single-test simulations at 500 and 750 dates detected slopes of 0.03 in about 10% and 12% of trials and slopes of 0.10 in about 53% and 70%. These stylized estimates exclude the additional forecasting and sensitivity criteria. The joint rule can have lower power. The [calibration review](CALIBRATION_NOTES_V2.md) is diagnostic only.

Freeze this file and the analysis implementation by normalized SHA-256 before extending the history. Verify synthetic tests and prior-stage inputs first. Record one evaluation, archive the matched rows, estimates, forecasts, decisions, exclusions and freeze receipt, and reuse that result for reporting. Any technical interruption must be documented. No outcome-dependent change to this design is permitted.
