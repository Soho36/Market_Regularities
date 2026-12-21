# V4 · Can ES and YM improve forecasts of a large NQ move?

## Scope and publication order

One comparison, one horizon and one event. Use the existing [V3 audit](https://github.com/Soho36/Market_Regularities/blob/0277293/V3_RESULTS.md) through December 31, 2018. Compare a model using only NQ information with one that adds ES and YM together. RTY lacks the required training history. V3's directional ES signal remains archived. Do not evaluate any observation from 2019 onward. This is exploratory reuse of the discovery period. There is no independent validation or trading backtest.

The protocol, synthetic power table, implementation and [lock](v4_discovery.lock.json) must be committed and pushed before building historical V4 labels, fitting the models or computing historical scores. Verify the remote commit ID. Record the full protocol commit ID in each run manifest. Keep later results separate. Halt on changed inputs, convergence failure or insufficient coverage. Record problems without changing gates after seeing results.

## Horizon choice

The [synthetic plan](V4_POWER_PLAN.md) specifies how we compared horizons. See [all synthetic outcomes](v4_power.csv). In 1,000 panels per horizon, the decision selected **30 minutes** before running the historical analysis.

| Minutes | At floor | Null detected | Detected at 0.5% | Detected at 1% | Advanced at 1% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 63.87% | 0.0% | 91.5% | 100.0% | 17.0% |
| 30 | 16.95% | 0.0% | 63.5% | 99.4% | 14.6% |
| 60 | 1.03% | 0.0% | 18.3% | 85.6% | 10.0% |

Fifteen minutes failed the floor rule. Thirty minutes had the highest half-effect detection among eligible windows. These are scenario results under a known baseline and approximate fitting. Detecting some gain and clearing the 1% minimum are different events. Zero observed false positives does not imply zero false-positive risk. Use only the selected horizon on historical data, regardless of realized threshold frequencies.

## Calendar and event definition

- Use the pinned pre-2019 V3 archive beginning June 7, 2010. The regular session spans 09:30–16:00 New York time. Only scheduled full days qualify. The previous scheduled full session's highest-volume complete valid quarterly contract supplies the current day for each market. Require valid complete 390-minute sessions. This retrospective screen can exclude interrupted or thin markets and is unavailable live. No carry-forward, overnight returns or intraday splices.
- Issue 12 forecasts each day at T = 10:00, 10:30, …, 15:30 New York time. Stop inputs at T−5, excluding the minute starting then. The last known price P is the NQ close of the minute starting at T−6. Store UTC times. The five-minute gap is a modeling assumption.
- For each [T, T+30) window let O be its first open and M the greater of window high minus O and O minus window low. The current O and M only label the outcome. A move in either direction qualifies. No need to infer the order in which the extremes occurred.
- Let m be the median of M/O for the **previous** 60 valid NQ windows at that same clock time within the prior 90 scheduled full sessions. Set the distance in ticks to max(20, ceil(P × m / 0.25)), rounding the quantity inside the ceiling to ten decimals first to suppress floating point noise. Flag a floor observation if the rounded-up value is ≤20. Distance D is ticks × 0.25 NQ points. The label is 1 if M ≥ D and 0 otherwise. Five points is a provisional minimum excursion for this research, independent of fees or attainable execution prices.
- Construct each market's features with its own history. Retain the common finite rows for NQ, ES, YM and the label, also for the NQ-only and slot-frequency benchmarks. Preserve the full calendar and exclusion counts. Days missing in another market do not erase available NQ history.

## Baselines and incremental information

The simple reference is the training fraction of hits at that slot. Both fitted models include an intercept, full sets of weekday and slot indicators, log(D/P), log((D/P) / max(m, 10⁻⁸)), and the following seven NQ features.

1. Log realized volatility over [T−20, T−5).
2. Log of the high/low log ratio over that same 15-minute window.
3. Absolute 15-minute log close/open return.
4. Log of 15-minute total volume.
5. Log realized volatility from the 09:30 open through the last available minute.
6. Log realized volatility of the previous scheduled full session, missing if that session was unavailable.
7. Log root mean square of the last five valid full-session realized volatilities among the preceding ten scheduled sessions.

Realized volatility is the square root of the sum of squared one-minute log returns, starting with the first open to first close of the specified interval and using consecutive closes thereafter. Reset at each session. Floor volatility and log high/low at 10⁻⁸ before taking their outer natural log. Add the same seven features for each of ES and YM to the joint model, plus each market's absolute difference from NQ in signed 15-minute log return. All 16 additions form a single block. No per-feature tests, interaction search or model selection.

## Annual prediction

Fit both ridge logistic regressions on all earlier calendar years, first predicting 2012 and last predicting 2018. Update trailing histories as observations arrive, keeping coefficients and standardization fixed within each forecast year. Require all seven years, with at least 200 distinct training sessions, 150 evaluation sessions, 20 rows per slot in each set and both classes in training.

Drop training constants. For each remaining predictor, including indicators, subtract the training mean and divide by the training population standard deviation. Minimize mean binary log loss plus 0.001/2 times the sum of squared non-intercept coefficients. Initialize at training log odds with zero slopes and use damped Newton steps until the gradient maximum absolute entry is ≤10⁻¹⁰ within 80 iterations. No tuning on evaluation years.

## One decision and its diagnostics

Use the Brier score, the mean of (forecast probability − binary outcome)². Every eligible forecast has equal weight. Define gain (%) = 100 × (1 − joint Brier / NQ Brier). Compare the pooled losses across all evaluation rows. Give annual gains and fixed probability bins [0,0.1), …, [0.9,1] with mean forecast, event frequency and count for both models. Calibration is descriptive.

Pair squared losses before resampling. Sum by Monday-based calendar week, with empty intervening weeks contributing zero. Sample circular blocks of four consecutive weeks with replacement, trimming to the original length. Use 9,999 replicates with NumPy default_rng seed 410920 plus block length and repeat with eight weeks. Recompute the pooled gain for each draw. The fifth percentile at each length is a one-sided approximate 95% lower bound. This conditions on the fitted forecasts, without refitting. Dependence across longer regimes and model selection uncertainty can remain.

Report positive statistical evidence only if **both lower bounds exceed zero**. Advance only if this holds and all three further checks pass.

1. The NQ-only model beats the slot-frequency reference in pooled Brier score.
2. Observed pooled gain from adding ES and YM is at least 1%.
3. At least five of seven years show strictly positive gain.

The 1% criterion is an observed practical minimum. The bounds test against zero. One joint comparison is registered, so no search over markets, horizons or thresholds will follow in this run. Record failures as well as successes. Stop after discovery and keep 2025–2026 sealed.
