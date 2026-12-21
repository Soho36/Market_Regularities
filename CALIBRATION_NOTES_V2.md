# V2 calibration review

These notes cover [amendment 1](RESEARCH_PROTOCOL_V2.md) and its pre-2019 diagnostics. The frozen slope, predictor ranks, error estimates, p-value formulas and selection rules are unchanged. Only copper passed the direction screen. With one survivor, the confirmation threshold is 5% for the two-sided test. The 1.67% threshold in the original simulation described the first Holm comparison with three survivors.

## What changed

The original placebo rotated the NQ return and baseline by a number of matched rows. Missing dates and holidays meant this could assign a Tuesday baseline to a Monday rank. Its reported standard error treated combinations of symbol and shift as independent and equally weighted. They share NQ observations, some symbols have more features than others, and the same feature participates in many shifts. Use those historical values for reproduction only.

The separate weekly diagnostic pairs a feature rank on a matched date with the NQ return and controls on a later matched date for that feature, exactly 13, 26, …, 260 calendar weeks ahead. Each offset is a whole number of weeks. Missing destinations drop out. Nothing wraps around to the start. The calendar weeks used for the variance estimate follow the shifted target dates, preserving gaps. Both dates must precede January 2019. The 250-date and 25-per-weekday minimums apply again after shifting.

The shifts are deliberately long, with no search for a favorable lag. They still share observations and can preserve seasonality or longer-term dependencies. The rates below describe sensitivity to changing the alignment. Only the synthetic experiment has a known zero effect. No standard error treating shifts as independent is reported.

## Results on discovery run `2cf249f04ad9`

Of 322 qualifying futures tests times 20 shifts, 6,145 fits met support and 295 fell short. At the 5% threshold, the pooled rates weight each evaluated fit equally. The last two columns describe the 20 offset-specific rates.

| Weekly lags | Normal reference | Calibrated reference | Median across offsets | Range across offsets |
|---|---:|---:|---:|---:|
| 4 | 5.52% | 290 / 6,145 (4.72%) | 4.64% | 0.93–10.14% |
| 8 | 6.12% | 280 / 6,145 (4.56%) | 4.35% | 0.93–9.46% |

With 750 dates, the independent synthetic experiment in the original calibration output found rejection rates of 5.26% and 5.17% at four and eight lags across 60,000 panels each. These simplified simulations cannot establish exact error control under actual market dynamics.

## Critical-value precision

The prior blanket tolerance of 0.005 was too tight. For 157 weeks and four lags, the implementation gives 2.048808 and the [Kiefer–Vogelsang Bartlett polynomial, Table I](https://users.ssc.wisc.edu/~behansen/718/KieferVogelsang.pdf#page=31) gives 2.054972. The difference is 0.006164. At eight lags the corresponding difference is 0.002929. The regression test checks a 0.01 tolerance at the specified bandwidths. This is a numerical benchmark for the approximation, separate from the Monte Carlo size check.

## Reproduce the weekly check

Run this optional offline command with an existing v2 discovery folder.

```powershell
.\venv\Scripts\python.exe calibration_v2.py data/v2/discovery-2cf249f04ad9 --calendar-placebo
```

The command saves trial counts, exclusions, p-values and per-offset summaries under `data/v2/calendar-placebo-<digest>/`. The output for this review was `calendar-placebo-3b5ccac27b17`. The original `calibration.csv` is unchanged. The weekly diagnostic has no role in selecting, tuning or confirming a candidate.
