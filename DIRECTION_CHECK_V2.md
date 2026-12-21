# v2 · Direction check, 2019–2021

Frozen on 17 December 2026, before any 2019–2021 association for the original futures was computed. [direction_v2.py](direction_v2.py) pins the SHA-256 of this file and stops if it changes. It implements the direction check of the [v2 protocol](RESEARCH_PROTOCOL_V2.md) for the leads of discovery run 2cf249f04ad9, which used the calibrated p-values of amendment 1 and sessions audit 18fdd965d177.

## Leads

| Slot | Discovery slope | 95% interval | Calibrated p | Forecast gain | Sign |
| --- | ---: | --- | ---: | ---: | :---: |
| NQ.v.0 mean_distance 5 | +0.145 | +0.056 to +0.234 | 0.0017 | +0.62% | + |
| HG.v.0 upper_wick 1 | +0.098 | +0.039 to +0.157 | 0.0014 | +0.42% | + |
| HE.v.0 log_return 1 | −0.067 | −0.123 to −0.012 | 0.017 | +0.31% | − |

No other slot enters. A failed lead is not replaced.

## Data

- Targets are accepted NQ cash sessions dated 2019-01-02 through 2021-12-31 from the same audit. They already served as Bitcoin discovery targets and trailing controls. Nothing dated 2022 or later is read.
- Predictors use the frozen formulas, ranks against the latest 252 of the prior 504 values, roll protections, the previous UTC weekday rule and one-hour availability. Source bars end on 2021-12-30.
- Before any statistic is computed, the rebuilt pairs and targets before 2019 must reproduce the discovery files exactly. Otherwise stop.

## Rule

For each lead, on 2019–2021 dates only:

1. Support: at least 250 matched dates and 25 of each weekday.
2. Sign: the slope of the same baseline-plus-rank regression has the discovery sign.
3. Forecasts: annual refits for 2019, 2020 and 2021, each trained on all earlier matched rows from 2011 onward. At least two evaluable years, with 200 training and 30 test rows. The pooled improvement, 100 × (1 − extended SSE / baseline SSE), must be positive.

A lead survives only if all three hold. Calibrated p-values with four and eight lags, intervals and yearly results are reported but do not decide. A lead with no real effect can pass this filter by chance. Passing only permits the confirmation test.

## Afterwards

- Freeze survivors with their discovery signs. Confirmation follows the protocol on 2022–2024: Holm at 5% over the survivors with calibrated four-week p-values, the same sign, positive pooled forecast improvement with annual refits and the same conclusion with eight lags. Its implementation is frozen in a separate document before any 2022–2024 outcome is read.
- If nothing survives, v2 ends without confirmation candidates. Discovery is not reopened to replace leads.
- January 2025 through November 2026 stays closed.
