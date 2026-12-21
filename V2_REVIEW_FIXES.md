# V2 review fixes after f92b59d

All methodological changes below concern verification, diagnostics and reporting. The historical slopes, calibrated p-values, screening rule and candidates are unchanged.

| Finding | Change | Check |
| --- | --- | --- |
| A revised 2019–2021 archive could validate against its own manifest. | Pin the full session content through 2021 independently of the supplied manifest. Require the discovery audit to agree. Check every original lead's date, rank and availability through 2021. | A revised 2019 close with a regenerated manifest and a revised post-2018 rank are rejected. |
| A stale or extra lead could escape selection checks. | Verify the complete decision tables, exact provisional set, signs, previous protocol text and direction rules. Match the replay to the sole positive HG survivor. | Changed membership, rejected rows and changed signs are tested. Numerical decision fields are fingerprinted to eight decimal places to tolerate library roundoff. Session and matched input checks are exact. |
| A checkout or path change could break the fixed discovery path. | Normalize text line endings before hashing Python, protocol and simulation text. Accept a supplied discovery folder or find a matching archive by content. | Rebuilt historical runs reproduce the same decisions under different identifiers. |
| Historical placebo shifts mixed weekdays and reused observations. | Add a separate, exact whole-week diagnostic without circular wrapping. Report spread over offsets. Keep the original diagnostic for historical comparison only. | [Calibration notes](CALIBRATION_NOTES_V2.md) give the method, 6,145 eligible shifts and limitations. |
| Documentation overstated precision and assumed three survivors. | Correct the benchmark tolerance to 0.01 for the tested cases and include the actual 157-week cases. One survivor gives a 5% confirmation threshold. | Four-lag critical value differs from the reference polynomial by 0.006164. |
| Historical reports obscured the stage and sensitivity. | Scope discovery wording to the discovery run. Show four- and eight-lag intervals and p-values in the direction report, plus concentration by year. | Reports render with the original and calibrated discovery formats. Copper's 2021 contribution is 96.1% of net direction-period improvement. |
| Confirmation must leave the final period closed. | Limit the minute prefix with a timestamp-only boundary check. Apply date and HG filters to the daily source. Verify the complete historical prefix before fitting. Check code and protocol hashes, claim a single run and serve subsequent requests from checked output. | Synthetic tests cover boundaries, later rows, incorrect symbols, insufficient support, sign, error reduction, both significance thresholds, changed code and corrupted output. |

## Historical reproduction before confirmation

Original directories under the ignored `data/v2/` remain available. The reviewed replay produced `sessions-8d7bf34b8232`, `discovery-6094a4b5b0f0` and `direction-2df2631d9ece`. The 2,890 scheduled NQ sessions have the original content hash. Both generations reproduce all 2,392 paired copper observations through 2021, including controls and targets.

The [confirmation rules](CONFIRMATION_V2.md) and [implementation receipt](confirmation_v2.lock.json) record the new evaluation separately. The fixed candidate is the one-day copper upper wick, with a positive sign. January 2025 onward is reserved.

## Result recorded after the freeze

The confirmation run used 698 of 747 scheduled full sessions. The conditional slope was +0.08495. The primary four-lag p-value was 0.04909 and the required eight-lag sensitivity p-value was 0.07764. With one candidate the cutoff was 0.05 for each. The sensitivity requirement failed.

| Evaluation year | Training rows | Test rows | Reduction in squared forecast error |
|---|---:|---:|---:|
| 2022 | 2,392 | 237 | +0.781% |
| 2023 | 2,629 | 233 | +0.125% |
| 2024 | 2,862 | 228 | +0.534% |

Pooled error fell by 0.491%. A separate calculation on the saved rows verified the slope, both standard errors, both p-values and all six annual error sums. The last target was December 31, 2024. The last copper observation was December 30, 2024. The minute reader checked the first timestamp at the boundary without decoding a later price. No 2025–2026 outcomes were used. The frozen v2 procedure ends here. No candidate advances and none is substituted.
