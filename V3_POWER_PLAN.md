# V3 · Design before examining intraday associations

## Scope and observation clock

Use only full Nasdaq sessions between June 7, 2010 and December 31, 2018. Do not enter the 2019–2021 direction period, 2022–2024 evaluation period or 2025–2026 holdout. V2 has already used historical sessions through 2024. Later reuse of those dates requires explicit disclosure. V3 is a new research question, with no continuation of the copper test.

Use one-minute NQ, ES, YM and RTY outright contracts. Use the previous scheduled full session's highest-volume complete valid contract. Avoid current-volume selection, forward filling and overnight returns. The 390-minute requirement is retrospective quality screening. This can exclude interrupted sessions. Quality flags do not enter any model.

Generate New York cutoffs every h minutes from 10:00 up to 16:00 exclusive for h in {5, 15, 30, 60}. At each T observe [T−20, T−5) and predict the NQ log return from the first open to the last close of [T, T+h). The five-minute gap is a modeling assumption without tick-level arrival evidence. There are 72, 24, 12 or 6 non-overlapping target windows per day. Predictors can overlap earlier windows. A day remains a cluster.

For every slot use a strictly trailing 60 valid observations among the previous 90 scheduled sessions at the same time. Divide NQ target returns by the root mean square of their own past values. Compute centered ranks with half weight for ties and multiply by sqrt(12). Each market supplies its 15-minute log return, log high/low, total volume, upper wick fraction and lower wick fraction. A zero range makes the wick fractions undefined.

## Power comparison

Fix the benchmark as ES return rank conditional on NQ's five ranks, log trailing target scale, slot indicators, weekday indicators and an intercept. This is a practical test of incremental information after controlling for common movement. Use 2016–2018 within discovery as a three-year design example. Keep days with all benchmark slots available under each horizon. Report actual lag-one dependence of predictors and NQ outcomes separately within days. Measure no real matched cross-market slopes or forecast gains before freezing.

Use 2,000 replicates at each horizon with seed 310721 plus h. Remove the controls from the predictor and scale the residual to unit RMS. Center NQ outcomes by slot, normalize the entire simulated noise pool to unit RMS, then independently resample the outcome profiles in circular blocks of 20 consecutive eligible sessions. A common random draw selects the entire day. This keeps intraday covariance and some volatility persistence. It breaks the original date alignment by design, though individual dates can coincide. Simulations condition on the historical regression design. They simplify time-varying residual variance and cannot establish actual null behavior.

Add effects 0, 0.01, 0.02, 0.03 and 0.05 in standardized outcome units per residualized predictor standard deviation. Estimate weekly Bartlett covariance from within-day grouped scores with 4 and 8 lags and the V2 calibrated reference. Keep each whole calendar week together, including zero scores for empty weeks. Report marginal and joint rejection at 5%, the joint rate at the first Holm threshold for 18 tests, and Monte Carlo standard errors. Estimate the number of independent rows with the same slope variance as 1 / simulated null slope variance. This equivalent count can exceed the raw count if dependence reduces variance. It applies only to this benchmark and noise model.

Choose the horizon with the greatest joint 5% rejection frequency for a 0.02 effect among horizons with both individual zero-effect rejection rates ≤ 6.5%. Break exact ties in favor of longer intervals. If none qualify, stop before discovery. This compares equal hypothetical standardized effects. It cannot show how real effect sizes scale with the prediction horizon. The forecast improvement and later validation requirements further reduce detection probability.

## Search budget

Freeze one horizon. Register six incremental tests per external market (ES, YM and RTY). Test each of its five ranks and absolute distance between source and NQ return ranks. The sixth measures disagreement in percentile units. Use the same baseline as above for all 18 tests and preserve unsupported slots in the Holm family. No alternative direction, threshold, window, session or feature combination is selected after discovery.
