# Daily feature research plan v1

**Question.** When a market condition is unusually high versus unusually low for that instrument, does the frequency of a bullish NQ candle differ two UTC dates later?

This is a proposal fixed before computing feature values. The [registry specification](config/feature_plan_v1.toml) defines the first experiment. The [planner](feature_plan.py) counts possible dates using only synchronization metadata. It never opens a price file. No performance estimates or trading rules are part of this step.

## One experiment

Take copper as an example. On a regular Monday, measure copper's five-position return using Monday's close and the close five regular copper dates earlier. Rank that return against its own trailing history, excluding Monday. If the rank is in the top fifth, record a high event. If it is in the bottom fifth, record a low event. At Wednesday 00:00 UTC, ask whether the Wednesday NQ candle will close above its open. Compare bullish frequencies after high and low copper returns. Do not select a copper-specific percentage, lag or preferred direction.

- Each test has one source feed, symbol, feature and window, one two-sided contrast and one target. The two tails are the two groups of one test.
- The target is `GLBX.MDP3 / NQ.v.0` on UTC date D. Its binary value is 1 when close exceeds open and 0 otherwise, including a doji. An absent or invalid target has no label.
- Use only the exact D−2 source date and the synchronization engine's regular `primary_pair` mask for evaluation. This restricts the question to Wednesday through Friday targets. It cannot establish a Monday effect or a US cash-session effect.
- Both feeds used here have a modeled one-hour delay after UTC midnight closes. Every input must be available strictly before D at 00:00 UTC. Historical feed corrections and actual delivery times remain unknown. Use quality flags only to filter the retrospective sample.
- Compute source features on each instrument's own calendar **before** joining to NQ. Target status, future availability, missingness patterns, eligibility flags and split labels are never predictors.

## A bounded feature menu

| Family | Rule | Windows | Count per futures series |
|---|---|---|---:|
| Momentum | Log change in close | 1, 3, 5, 10, 20 | 5 |
| Volatility | Mean log high/low range | 1, 5, 20 | 3 |
| Candle shape | Absolute body, upper wick, lower wick and close location as fractions of range | 1 | 4 |
| Market structure | Position versus previous channel and distance from previous mean close | 5, 20 | 4 |
| Consecutive direction | Signed length of the current run, capped at five | 5 | 1 |

The windows represent a single bar, a short move, roughly one week, two weeks and one month. They count scheduled regular source dates, not calendar days. Five is the weekly cap on streaks. These are design choices, not optimized parameters. The formulas and required input lengths are in the TOML file. The menu deliberately excludes a sweep of neighboring lookbacks, hand-picked cutoffs, feature combinations and new prediction horizons.

The original 20 futures and Bitcoin each have 17 tests. NQ's 17 are own-history controls. The 20 XNAS ETFs each have five single-bar tests, limited to range and shape until corporate actions are handled. The consolidated copy is reserved for feed comparison. Its overlapping observations cannot count as independent evidence. The full family has **457 tests**, including controls and tests that prove infeasible. Economic intuition does not change the rules.

### Exact definitions and failure modes

1. Index positions on each source's scheduled regular UTC dates, retaining empty positions. Weekends, closed dates and shortened sessions have separate records and do not enter these windows. A missing, invalid, degraded, unknown or switch position invalidates any window containing it. Never fill it. An intervening contract change breaks a window even on a skipped Sunday. Check contract IDs across the window when prices are eventually read.
2. In formulas O, H, L and C denote open, high, low and close. Index t is the source date. Slices `[t-w:t]` exclude t. The channel can exceed 1 or fall below 0. Use the prior w closes for the mean. Compute returns directly from regular endpoints after checking all w+1 positions. The audit's previous-bar return may refer to a weekend.
3. Require finite inputs, positive arguments for logarithms and positive denominators. A zero-range candle has missing shape features. A doji has streak zero. Otherwise count equal, nonzero directions backward from t until a change or doji, multiply by the current sign and require the complete five-position window. Never replace undefined results with zero.
4. For each distinct series, feature and window, take the latest 252 valid feature values among the **previous** 504 scheduled regular source positions. Require all 252. This uses about one year of observations with a two-year limit on stale history. Fully formed historical values from different contracts may be compared, while no individual value spans contracts. At every forecast, roll the reference forward using only known observations. Do not fit thresholds on the full sample or on NQ-selected dates.
5. The percentile equals (number strictly below the current value + half the number tied) / 252. Low means percentile ≤ 0.20 and high means ≥ 0.80. Use the same rule for all features, including streaks. Never break ties randomly. The middle contributes to the baseline. Quintiles balance extremity with available sample size. They do not guarantee equally sized tails.

## Chronological evidence

Split by NQ target date. Past features may warm up a later block. Later observations cannot inform earlier decisions.

| Sources | Discovery | Direction check | Common confirmation | Reserved final period |
|---|---|---|---|---|
| Original futures | Through 2018 | 2019–2021 | 2022–2024 | Jan 2025 – Nov 2026 |
| Bitcoin and XNAS ETFs | Through 2021 | None | 2022–2024 | Jan 2025 – Nov 2026 |

The later starts leave too little pre-2019 history after warm-up. State which series lack a separate direction check. Freeze the candidate list and the sign of each discovery contrast before opening confirmation outcomes. Require matching sign in the direction check where applicable. Keep the final period sealed until all choices are frozen. Access to coverage metadata does not amount to a performance test.

For each stage and test, report eligible dates, exclusions, counts per tail, bullish frequencies and their percentage-point difference. Compare on matched dates. Within each NQ weekday, compute high, low and unconditional rates on that test's eligible sample. Average each rate with equal weight across Wednesday, Thursday and Friday. This prevents a different weekday mix from masquerading as a signal. The primary contrast is high minus low. Show the unconditional rate for context. Do not compare against an all-history NQ average.

Require at least 30 observations per tail per stage and at least five per tail per target weekday. These are screening floors, not a power guarantee. A failed floor means insufficient evidence. Record nulls, sign reversals and inconclusive results. Never widen a tail to rescue a candidate.

### Validation protocol for the later statistical engine

- Advance chronologically through confirmation with frozen definitions and rolling, past-only ranks. Report annual counts and effects for stability alongside the pooled three-year contrast. Annual results cannot select an alternative window or subgroup. [Rolling-origin evaluation](https://otexts.com/fpp3/tscv.html)
- To account for dependence, resample consecutive blocks of four calendar weeks jointly across sources, preserving weekday, missingness and the paired condition/outcome records. Use a circular moving-block bootstrap on the frozen confirmation records, indexed by Monday of the target week. Sample until the original week count is reached and trim excess weeks. Use 99,999 replicates and seed 20261215. Report a 95% block interval and approximate two-sided centered bootstrap p-value, counting absolute deviations from the observed contrast at least as large as its absolute value, with one added to numerator and denominator. Undefined resamples count as exceedances. With over 5% undefined, mark inconclusive. Repeat with eight-week blocks as a stability check only. [Time-series block resampling](https://stat.ethz.ch/R-manual/R-devel/library/boot/html/tsboot.html)
- Apply [Holm correction](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) at 5% over all 457 slots. Give any skipped or unreliable test p = 1 for adjustment. Dependence between markets does not justify deleting weak tests from the denominator. Approximate bootstrap p-values still depend on adequate coverage and stability. Require the discovery sign, adjusted significance and stable sign under the sensitivity check. Report effect size and uncertainty even when a test passes.
- Only frozen survivors can reach the final period. Evaluate once with the same contrast and support rules, correcting across survivors. No survivor is an acceptable result. A new search after seeing final results needs new unseen evidence. A predictive association alone establishes neither causality nor profitability.

## Reproduce the planning check

Run ` .\venv\Scripts\python.exe feature_plan.py ` after building the synchronization tables. The command writes two CSVs under `data/daily/plans/v1-<digest>/`. The digest covers this text, planner, definitions, source lists and calendar report. Preserve each version when amending the study.

- `registry.csv` enumerates test IDs, expressions and required positions.
- `calendar_limits.csv` counts the maximum possible ranked observations per stage before numerical checks and tail assignment. Blank validation means no separate direction check. `calendar_possible` means every applicable stage has at least 60 potential dates. Even 60 dates may yield very few qualifying events. No holdout row is read by this check.

Before running outcomes, test price calculations on synthetic fixtures, including an unseen-future perturbation, and verify feature values on the discovery period only. Log the registry digest, data versions, test ID, stage and rejection reason for every slot.
