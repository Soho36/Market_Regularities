# V4 results · Forecasting 30-minute NQ moves

**Do not advance the combined ES and YM model.** Adding the two markets to NQ reduced pooled squared probability error by 0.2742%. The gain fell short of the registered 1% minimum, improved four of seven years and failed both uncertainty checks. This finding applies to the registered features, model and horizon.

[Published protocol](https://github.com/Soho36/Market_Regularities/blob/5de89e0a2100edf90decc29568386e76fc58c461/RESEARCH_PROTOCOL_V4.md) · [Frozen implementation](https://github.com/Soho36/Market_Regularities/commit/5de89e0a2100edf90decc29568386e76fc58c461) · [Synthetic design comparison](https://github.com/Soho36/Market_Regularities/blob/5de89e0a2100edf90decc29568386e76fc58c461/v4_power.csv)

## How well did the forecasts work?

Each forecast estimated the probability of NQ moving at least a specified distance above or below the 30-minute window open. The threshold was at least five NQ points and adjusted to the previous 60 valid windows at that time of day. The median was seven points, with the minimum in force for 16.37% of the evaluation windows. There were 9,868 hits in 20,004 forecasts on 1,667 days (49.33%).

The Brier score averages squared probability errors. Lower is better. The historical event frequency for each time slot provided the simple benchmark. The NQ-only model reduced its score by **25.58%**. That is a descriptive benchmark comparison within discovery. The sole registered test concerned the additional contribution from ES and YM.

| Registered check | Observed | Decision |
| --- | ---: | --- |
| NQ-only Brier below time-slot benchmark | 0.186827 vs 0.251039 | Met |
| Joint model gain ≥1% relative to NQ alone | +0.2742% | Missed |
| Positive annual gain in at least five years | 4 of 7 | Missed |
| One-sided 95% lower bound above zero, four-week blocks | −0.0218% | Missed |
| One-sided 95% lower bound above zero, eight-week blocks | −0.0439% | Missed |

## Results by year

The initial training data began in June 2010. Evaluation used expanding earlier-year training sets and identical eligible forecasts for all three models. Pooled scores weight each forecast equally. Gains are relative reductions in Brier score after adding ES and YM.

| Year | Forecasts | Hit rate | Median NQ points | Slot Brier | NQ Brier | Joint Brier | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2012 | 2,700 | 46.07% | 5.25 | 0.248020 | 0.207373 | 0.207935 | -0.2709% |
| 2013 | 2,796 | 42.42% | 5.25 | 0.243474 | 0.206927 | 0.205150 | +0.8588% |
| 2014 | 2,628 | 52.78% | 6.25 | 0.257852 | 0.179620 | 0.177872 | +0.9733% |
| 2015 | 2,976 | 51.04% | 8.5 | 0.253258 | 0.180533 | 0.180576 | -0.0239% |
| 2016 | 3,012 | 46.12% | 8.25 | 0.248797 | 0.182297 | 0.181272 | +0.5623% |
| 2017 | 2,916 | 48.22% | 6.75 | 0.250531 | 0.194742 | 0.196375 | -0.8386% |
| 2018 | 2,976 | 58.37% | 14.75 | 0.255416 | 0.158789 | 0.157443 | +0.8473% |
| Pooled | 20,004 | 49.33% | 7 | 0.251039 | 0.186827 | 0.186315 | +0.2742% |

## Interpretation and reproducibility

The event concerns the size of an excursion and says nothing about which direction occurs first or what a trader could earn. The complete-session requirement can exclude interruptions. These years have been reused across discovery studies. V4 evaluated no observations from 2019 onward.

The remote master reference matched protocol commit `5de89e0a2100edf90decc29568386e76fc58c461` before the historical run. The local archive `data/v4/discovery-91af56e9fe92/` contains the report, paired probabilities, calibration bins, coverage, annual scores, frozen rules and a manifest. The row-level research archive stays local.

An independent reconstruction from the audited minutes reproduced all 20,004 thresholds, event labels and forecast times, including 476 events exactly at the barrier. All 500,100 predictor values matched within 2 × 10⁻¹¹. Separate calculations reproduced all 14 annual logistic fits to within 2 × 10⁻¹² in probability and both 9,999-draw weekly block bounds.
