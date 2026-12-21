# V3 results · ES return and the next five minutes of NQ

**Archive the ES return lead.** It was the only one of 18 features to pass both Holm corrections and the exploratory forecast screen. Its incremental effect was small, and adding ES increased forecast error in the last two evaluation years. We have no evidence here of a profitable trading rule. No V3 validation on 2019 or later dates was run.

[Protocol](RESEARCH_PROTOCOL_V3.md) · [Power plan](V3_POWER_PLAN.md) · [Local lock](v3_discovery.lock.json) · [Implementation](https://github.com/Soho36/Market_Regularities/commit/40bdf4b4f02170d8e72a29d897a7c411bea8d0c3)

## What the estimate means

Between June 7, 2010 and December 31, 2018, we tested information from a 15-minute window ending five minutes before each NQ forecast. After accounting for the five NQ features, trailing volatility, weekday and time of day, a stronger ES return rank was associated with a slightly lower subsequent NQ return. The fitted slope was −0.01898 (pointwise 95% four-lag interval −0.03125 to −0.00670). The raw two-sided p-values were 0.00271 and 0.00254.

One standard deviation of the incremental ES signal corresponded to −0.008825 units of trailing NQ return RMS. At the median historical scale that is approximately **−0.10 NQ tick**. This translation uses the median of window opening price × trailing log-return RMS × effect / 0.25, with the [NQ tick size](https://www.cmegroup.com/markets/equities/nasdaq/e-mini-nasdaq-100.contractSpecs.html). It is a conditional forecast shift. No fills, spreads, commissions or trading decisions were modeled.

## Complete discovery registry

The ES tests used 148,032 windows on 2,056 days, YM used 143,352 on 1,991 days and RTY used 19,008 on 264 days. Columns give the effect per residual predictor standard deviation in trailing NQ RMS units, two weekly Holm-adjusted p-values, pooled reduction in squared forecast error and annual slope sign agreement. The corrections each cover all 18 tests. RTY lacked sufficient earlier training history for annual forecasts.

| Market | Feature | Effect | Holm 4w | Holm 8w | Forecast gain | Signs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ES | ret | -0.00882 | 0.04879 | 0.04574 | +0.00506% | 7/7 |
| ES | range | -0.00509 | 0.70257 | 0.67235 | -0.00358% | 4/7 |
| ES | volume | -0.00010 | 1.00000 | 1.00000 | -0.00241% | 2/7 |
| ES | upper | +0.00135 | 1.00000 | 1.00000 | -0.00067% | 3/7 |
| ES | lower | +0.00088 | 1.00000 | 1.00000 | -0.00239% | 3/7 |
| ES | disagreement | -0.00476 | 1.00000 | 1.00000 | -0.00226% | 5/7 |
| YM | ret | -0.00710 | 0.23389 | 0.25498 | -0.00052% | 6/7 |
| YM | range | -0.00073 | 1.00000 | 1.00000 | -0.00783% | 2/7 |
| YM | volume | +0.00067 | 1.00000 | 1.00000 | -0.00094% | 4/7 |
| YM | upper | +0.00108 | 1.00000 | 1.00000 | -0.00120% | 5/7 |
| YM | lower | +0.00213 | 1.00000 | 1.00000 | -0.00252% | 3/7 |
| YM | disagreement | -0.00025 | 1.00000 | 1.00000 | -0.00118% | 4/7 |
| RTY | ret | +0.00846 | 1.00000 | 1.00000 | N/A | N/A |
| RTY | range | -0.00265 | 1.00000 | 1.00000 | N/A | N/A |
| RTY | volume | +0.00558 | 1.00000 | 1.00000 | N/A | N/A |
| RTY | upper | -0.00620 | 1.00000 | 1.00000 | N/A | N/A |
| RTY | lower | -0.00590 | 1.00000 | 1.00000 | N/A | N/A |
| RTY | disagreement | -0.00489 | 1.00000 | 1.00000 | N/A | N/A |

## Forecast stability

Both models trained on prior calendar years only, with the same evaluation rows. Across 124,416 forecasts, adding ES return reduced pooled squared error by **0.00506%**. The slope was negative in all seven evaluation years. Forecasts improved in four.

| ES return | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Error reduction | +0.01927% | +0.00869% | −0.00769% | +0.01112% | +0.02246% | −0.00862% | −0.00433% |

## Interpretation and limitations

- Five minutes maximized simulated detection for an equal standardized effect at every horizon. The selection rule did not require a minimum move in ticks. Requiring complete sessions retrospectively can also exclude interrupted markets.
- A post-discovery sensitivity check reused the 2,000 simulated 2016–2018 draws. Multiplying the fitted slope by the benchmark residual ES standard deviation (0.48897) and dividing by the centered outcome RMS (1.15147) gives −0.008059 in simulation units. At that shift 889 draws (44.45%) passed both single-feature significance checks. At half strength 274 (13.70%) passed. These assumptions omit the forecast-gain screen and the possibility that selection inflated the estimate.
- All annual comparisons are within discovery. The local lock predates the saved results by about 19 seconds. The protocol and implementation first appeared together in Git after the run. There was no independent advance publication.
- Local artifacts were generated under `data/v3/` from audit `54df9958231b` and power `8c228c73e7fd`. Report run `9fd2563d7d69` has the same numerical tables as first run `95006180392a`. Only aggregate results are published.
