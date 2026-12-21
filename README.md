# MarketRegularities

We want to measure how often a market outcome occurs after an observable condition and compare that frequency with the baseline over the same eligible dates. The first proposed question is whether information available before a Nasdaq session helps predict a close above that session's open.

Our first target is whether Nasdaq-100 futures (NQ) close above their open on a UTC calendar day. The forecast cutoff is 00:00 UTC at the start of that day. The three stocks in [config/daily.toml](config/daily.toml) remain a separate download test.

## Probability of a large NQ move (v4)

The [V4 protocol](RESEARCH_PROTOCOL_V4.md) asks whether ES and YM together improve the probability forecast of a move in either direction over 30 minutes. The distance is at least five NQ points and scales with recent movement at the same clock time. The [design plan](V4_POWER_PLAN.md) and [simulation table](v4_power.csv) explain why this horizon was selected using synthetic observations. Only one historical comparison is registered, with all evaluation forecasts in 2012–2018 and earlier training beginning in 2010.

The protocol, code and [lock](v4_discovery.lock.json) are published together before historical discovery. For an offline replay from the Git checkout, use the same local discovery-only V3 audit described below. The command checks the published lock, source and archive hashes before reading the calendar. No download is needed. The synthetic comparison can be reproduced separately with `v4_power.py`, which rewrites `v4_power.csv` in the current directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$protocolCommit = git log --diff-filter=A -1 --format=%H -- v4_discovery.lock.json
.\venv\Scripts\python.exe run_v4.py "data/v3/audit-54df9958231b" --protocol-commit $protocolCommit
```

Outputs under `data/v4/discovery-<digest>/` include an offline report, calendar, paired forecasts, annual Brier scores, coverage, calibration and reproducibility records. Keep row-level inputs and outputs local. Publish aggregate conclusions separately and keep observations from 2019 onward out of this run.

## Five-minute NQ discovery (v3)

**[V3 results](V3_RESULTS.md)** · ES return was the only one of 18 features to pass both Holm corrections. It reduced pooled squared forecast error by 0.00506% and worsened forecasts in 2017 and 2018. We archived the lead without testing later periods.

The [power plan](V3_POWER_PLAN.md) compares 5-, 15-, 30- and 60-minute forecasts with simulated outcomes. The [frozen protocol](RESEARCH_PROTOCOL_V3.md) and [input and code hashes](v3_discovery.lock.json) fix a five-minute NQ target and 18 tests across ES, YM and RTY. Each test adds one 15-minute observation to a baseline built from NQ itself, time of day and weekday. The last predictor minute ends five minutes before the forecast.

V3 uses full Nasdaq sessions from June 7, 2010 through December 31, 2018 only. Annual forecasts train on earlier years within discovery. Later periods require a separate protocol. Full-session quality screening can exclude interrupted days. Overlapping predictor windows make adjacent observations dependent.

Run offline with the existing local minute archives. Supply the root containing the four paths listed in `v3_audit.SOURCES`. The uncompressed parent DBNs require adjacent `condition.json` files. ES uses the sorted UTC CSV and the project's existing `data/conditions/GLBX.MDP3.json`. All archives must extend past the discovery boundary. The reader stops at that boundary. The NQ session aggregates must match the pinned V2 discovery history.

```powershell
$env:OPENBLAS_NUM_THREADS = '3'
.\venv\Scripts\python.exe v3_audit.py "<archive-root>"
.\venv\Scripts\python.exe v3_power.py "data/v3/audit-54df9958231b"
.\venv\Scripts\python.exe run_v3.py "data/v3/audit-54df9958231b" "data/v3/power-8c228c73e7fd"
```

Check the printed audit and power folders against these pinned IDs. Discovery verifies their contents before reading the calendar. Changes to source data, the locked analysis or numerical libraries can change the hashes. Preserve the existing lock if a rerun differs. The audit saves accepted minutes, contract choices and exclusions. Power saves all four calendars and the simulation table. Each discovery directory under `data/v3/` contains a self-contained `REPORT.html`, coverage, results for all 18 tests, annual comparisons, the power table and the frozen rules. No download or API key is needed.

## Cash-session discovery (v2)

[The frozen v2 design](RESEARCH_PROTOCOL_V2.md) asks whether a ranked observation from the previous weekday improves forecasts of the next NQ 09:30–16:00 New York return, normalized by past volatility. It reuses v1 daily inputs and the registry. Run the daily audit, synchronization and planning steps below first. No additional downloads are needed if the original uncompressed GLBX.MDP3 NQ.FUT minute DBN and adjacent `condition.json` are already local.

Run the following offline commands from the repository root. Replace the three placeholders with the local DBN path and the directories printed by the audit and discovery commands.

```powershell
.\venv\Scripts\python.exe nq_sessions.py "<archive.dbn>"
.\venv\Scripts\python.exe simulate_power.py
.\venv\Scripts\python.exe calibration_v2.py "<sessions-folder>"
.\venv\Scripts\python.exe run_v2.py "<sessions-folder>"
.\venv\Scripts\python.exe v2_report.py "<discovery-folder>"
```

Under `data/v2/`, the audit saves a contract and exclusion log plus one row per scheduled full session. The simulation saves rejection frequencies and Monte Carlo standard errors. The calibration check saves false-positive rates for synthetic panels and for discovery ranks paired with shifted NQ outcomes. Each discovery folder includes an offline `REPORT.html`, the protocol, simulation, audit summary, calendar, matched ranks, all test decisions, annual forecast comparisons and unconditional decile summaries on matched dates. The daily source ranks use the v1 formulas. The calendar stores an overlapping target history per source group for trailing controls. Use the matched rows to identify evaluated dates. Coverage exclusions and pre-forecast warm-up mean that forecast counts are smaller than regression counts.

After discovery, the frozen [2019–2021 direction check](DIRECTION_CHECK_V2.md) runs once for the original-futures leads. It refuses to run if its rules file or the pinned discovery leads changed, and it stops unless the rebuilt inputs before 2019 reproduce discovery exactly. Results go to `data/v2/direction-<digest>/`.

```powershell
.\venv\Scripts\python.exe direction_v2.py "<sessions-folder>" --discovery "<discovery-folder>"
```

The discovery report is exploratory. Its original futures stop before 2019 and Bitcoin before 2022. All readers exclude later prices from analysis. The audit requires an uncompressed, chronologically ordered DBN v3 file with minute records, UTC timestamps and dated symbol mappings. It checks contract IDs against the existing daily archive only after selecting the previous session's volume leader.

## Copper confirmation (v2)

The [review log](V2_REVIEW_FIXES.md) describes the verification and reporting fixes. The [weekly placebo](CALIBRATION_NOTES_V2.md) uses pre-2019 observations and leaves the historical selection unchanged. See [the frozen rules](CONFIRMATION_V2.md) and [the implementation hashes](confirmation_v2.lock.json) for the copper-only 2022–2024 evaluation.

Use the archive and three matching historical directories from the preceding steps.

```powershell
.\venv\Scripts\python.exe confirmation_v2.py "<archive.dbn>" "<sessions-folder>" "<discovery-folder>" "<direction-folder>"
.\venv\Scripts\python.exe confirmation_report.py
```

The first invocation verifies the prior stages and creates an exclusive start record before evaluating. Later calls verify and reuse `data/v2/confirmation-2022-2024/`. An interrupted run leaves a start record. Investigate it before any recovery. Preserve the receipt and outputs. The confirmation command has no holdout option.

The report command reads the saved results only. The 2022–2024 evaluation failed the required eight-lag check. See the [outcome and safeguards](V2_REVIEW_FIXES.md). No v2 candidate advances to the final period.

## Daily universe

The initial data ends on November 30, 2026. Each file uses an exclusive end date of December 1.

| Request | Feed | Start | Purpose |
| --- | --- | --- | --- |
| [Futures](config/futures.toml) | GLBX.MDP3 | 2010-06-07 | 20 markets across indices, rates, energy, metals, grains, livestock and currencies |
| [Bitcoin](config/bitcoin.toml) | GLBX.MDP3 | 2017-12-17 | CME Bitcoin futures from [launch](https://www.cmegroup.com/notices/ser/2017/12/SER-8051R.html) |
| [ETFs](config/etfs.toml) | XNAS.ITCH | 2018-05-01 | 20 funds traded on Nasdaq |
| [ETF summaries](config/etfs_summary.toml) | EQUS.SUMMARY | 2024-07-02 | The same 20 funds on a separate consolidated feed |

Use the commands below with `--config config/futures.toml` or another file from the table. After all four downloads, run the audit once with `--refresh-conditions` to fetch quality metadata. Subsequent audits can run offline.

```powershell
.\venv\Scripts\python.exe audit_daily.py --refresh-conditions
.\venv\Scripts\python.exe audit_daily.py
```

Open `data/daily/coverage.html` for the grouped map or `data/daily/coverage.csv` for the underlying counts. The audit compares each Parquet file with its original DBN, checks symbols, date bounds and duplicate keys, and saves a separate annotated Parquet file for each request in `data/daily/`. Keep the feed identifier when comparing ETF sources. The [summary feed](https://databento.com/docs/datasets/equs-summary) uses the final 20:15 ET publication, including post-market volume.

- `condition` reports feed-wide date quality. A degraded date warrants review even if an individual bar passes basic price and volume checks (`bar_valid`).
- [Continuous futures](https://databento.com/docs/conventions/symbology) use `stype_in = "continuous"` and `.v.0` for the top contract by previous-day volume. Prices remain unadjusted. `contract_changed` marks every instrument ID switch, including switches back.
- `return_from_prev_bar` is the fractional close-to-close change between consecutive observations for the same futures symbol. It is missing at a switch, at the first bar, or if either endpoint has a quality warning, invalid bar or nonpositive close. A gap can span multiple dates. Break longer return windows at every excluded transition. ETF returns await corporate action checks.

## Synchronize the daily research calendar

After the audit, run the following offline from the project root. Rebuild whenever the input files change.

```powershell
.\venv\Scripts\python.exe sync_daily.py build
.\venv\Scripts\python.exe sync_daily.py show 2024-07-10 --lag 2
.\venv\Scripts\python.exe sync_daily.py show 2024-07-09 --latest
```

The calendar includes every UTC date between the first and last observed NQ dates. An ordinary bar labelled Monday covers Monday 00:00 UTC up to Tuesday 00:00 UTC, end exclusive. [Databento](https://databento.com/docs/schemas/ohlcv) labels it with the beginning of that interval. The engine requires modeled availability **strictly before** the cutoff. By default it adds a one-hour buffer after the interval ends. For EQUS.SUMMARY the separate clock uses the approximate 20:15 New York publication on the labelled date plus the buffer, including daylight saving changes. These are assumptions for a historical study. The files cannot establish contemporaneous delivery, past revisions, or when later quality assessments became known. The build option `--buffer-hours` changes the margin and regenerates the tables.

Lag means exact calendar days, including weekends. At Wednesday midnight Monday is usable under this model, and Tuesday is pending. Lag 1 is diagnostic only. Lag 2 is the initial study and lag 3 includes Friday to Monday. Keep lags separate. A missing observation stays missing. The latest lookup reports age and warnings for inspection only. It never substitutes older prices.

| Output under `data/daily/sync/` | Use |
| --- | --- |
| `nq_calendar.csv` | All target dates, including missing NQ bars, weekend dates and session flags |
| `source_calendar.parquet` | Per-feed and per-symbol source dates, modeled times, status and calendar name. Includes three days of leading padding. |
| `lag1.parquet`, `lag2.parquet`, `lag3.parquet` | Exact source-to-cutoff matches with separate source and target diagnostics |
| `coverage.csv` | Date counts, eligible pairs and primary pairs by feed, symbol, lag and cohort |

Use `primary_pair` for the regular-weekday sample. Both observations must exist, pass basic checks, have available feed quality and avoid a contract switch. `eligible_pair` also allows weekend and special-session studies. Inspect both day types when flags overlap. [Exchange calendar](https://pandas-market-calendars.readthedocs.io/en/latest/) flags describe the session with the same date, not the precise hours of a UTC candle. A closed date can contain an evening reopening. Weekend takes priority, including for Bitcoin. No bars are merged, imputed or deleted.

For source-only queries, use `sync_daily.snapshot(date, lag)` for diagnostics or `sync_daily.predictors(date, lag)` for eligible regular source OHLCV. Pass a Python `datetime.date` and optionally `source_type="weekend"` to the latter for a separate experiment. It does not filter on the target outcome or availability. Treat target status, pair eligibility and retrospective quality flags as sample diagnostics only. Never feed them to a prediction model. The calendar build reads no prices or labels and does not choose a train/test split.

## Plan feature experiments before measuring outcomes

Read [the v1 research protocol](FEATURE_PLAN.md) and its [feature definitions](config/feature_plan_v1.toml). After synchronization, run `.\venv\Scripts\python.exe feature_plan.py` to enumerate the proposed comparisons and check calendar support. This step uses metadata only and leaves the reserved period out. The output folder under `data/daily/plans/` contains the test registry and per-test calendar limits. A feasible count does not establish a predictive relationship.

## Calculate discovery features

Run `.\venv\Scripts\python.exe build_features.py` after generating the v1 registry. The offline engine uses plan `v1-4061e6d8d451`. It filters prices by the **target date** before loading them. Original futures end before January 2019. Bitcoin and XNAS ETFs end before January 2022. The ETF summary feed is excluded. No target labels or statistical tests are calculated.

The engine computes each feature on scheduled regular source dates before joining to eligible NQ dates. It preserves missing positions and checks contract changes even on skipped weekends. Each rank compares with the latest 252 valid values in the previous 504 positions, excluding the current value. Ties receive half weight. Matched dates are Wednesdays through Fridays under the two-calendar-day lag.

Each build writes a directory under `data/daily/features/v1-4061e6d8d451/` keyed by a digest of the engine, configuration, registry with discovery limits and filtered inputs.

| File | Contents |
| --- | --- |
| `source_features.parquet` | All scheduled regular positions per test, raw values, ranks and buckets. Undefined windows and missing rank history remain separate. |
| `discovery_pairs.parquet` | Same columns plus the exact NQ cutoff for matched observations. Join to the registry on `test_id`. |
| `support.csv` | Per-test counts and the discovery screen of 30 per tail and five per tail per target weekday. |
| `annual_support.csv` | Counts by target year for coverage and stability checks. |
| `annual_ranges.csv` | Median one-bar log high/low range and median percentile by source year, before NQ alignment. The number of valid and ranked observations can differ during warm-up. |
| `manifest.json` | Plan ID, input digest, exclusive discovery bounds and totals. |

Use the annual summaries to check for volatility shifts. Ranks can remain elevated during a rapid change in volatility. The support screen measures sample size only. Keep the approved evaluation periods and inspect annual effects separately when testing associations later.

## Evaluate discovery associations

Run `.\venv\Scripts\python.exe run_discovery.py` after the feature build. It checks the registry, feature coverage and lag, then reads NQ open and close only for the exact target dates required by the supported discovery tests. It has no option to run validation, confirmation or final evaluation. NQ dates in 2019–2021 are used for Bitcoin and ETF discovery only. They are shared market history, so a later direction check for the original futures should keep those hypotheses fixed.

The command prints the output folder under `data/daily/discovery/`. Pass that path to `.\venv\Scripts\python.exe discovery_report.py <folder>` for a Markdown summary. The CSVs are the full record.

- `results.csv` includes every registered slot. Rates are fractions. `delta_pp` is the high-minus-low difference in percentage points, weighting Wednesday, Thursday and Friday equally. The baseline uses all ranks on each test's matched dates, including the middle. Skipped tests count as p = 1 for Holm correction.
- `weekday.csv` provides the denominators and bullish counts behind each rate. Weekday codes 2, 3 and 4 mean Wednesday, Thursday and Friday. `annual.csv` repeats the calculation by year. Rates with a missing weekday are undefined. Annual cells are descriptive and can be very small.
- `directions.csv` records every discovery sign or exclusion. These signs are exploratory. Keep them fixed before evaluating later periods. `manifest.json` identifies the run, inputs and bootstrap settings.

The engine applies the planned confirmation-style uncertainty checks to discovery as diagnostics. It draws 99,999 circular moving-block samples of four weeks, then repeats with eight weeks. All tests share each draw over the union of discovery calendar weeks, with absent observations left absent. Individual 95% percentile intervals are unadjusted. The two-sided p-values use centered bootstrap differences. Holm adjustment covers all 457 slots separately for each block length. Four weeks is primary. Do not select the better block length or interpret a discovery result as independent confirmation.

## Run the pilot in PowerShell

Use Python 3.12 from the project root. For a fresh checkout, create the environment and install the dependencies once.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

**1. Preview the request offline.** The default configuration requests AAPL, MSFT and NVDA on XNAS.ITCH for January 2024. The end date is exclusive.

```powershell
.\venv\Scripts\python.exe download.py plan
```

**2. Get a quote.** Set `DATABENTO_API_KEY` in the environment or put it in the ignored project file `.env`. Copy [.env.example](.env.example) to `.env` if needed. The environment takes precedence. Keep keys out of code, chats and configuration files tracked by Git.

```powershell
.\venv\Scripts\python.exe download.py estimate
```

**3. Download only after reviewing the quote.** The example below accepts an estimated price of up to one US cent. It may incur a charge. Use `--max-usd 0` to accept only a zero estimate. The command checks a fresh [Databento cost estimate](https://databento.com/docs/api-historical/metadata/metadata-get-cost) before requesting data. This limit applies to one estimate and cannot enforce a billing cap at the provider.

```powershell
.\venv\Scripts\python.exe download.py download --max-usd 0.01
```

To change symbols or dates, edit the TOML file or supply `--config config/my-request.local` to each command. Use unquoted ISO dates, explicit symbols (raw by default) and either `ohlcv-1d` or `ohlcv-1h`. One configuration produces one multi-symbol [historical request](https://databento.com/docs/api-historical/timeseries/timeseries-get-range).

## Output and reruns

The command prints the folder under `data/databento/<dataset>/<schema>/`. The folder name includes both dates and a hash of the request. Reordering symbols leaves the hash unchanged.

| File | Contents |
| --- | --- |
| `request.json` | Request parameters, UTC request time and estimated USD cost. This can exist after a failed transfer. |
| `bars.dbn.zst` | Original compressed vendor data |
| `bars.parquet` | Bars with UTC timestamps, symbol mappings, instrument IDs, prices and volume |
| `manifest.json` | Total rows, counts by symbol and symbols with no bars |

A completed request is skipped. If conversion fails, repeat the download command to rebuild from the saved DBN offline. An interrupted transfer without a completed DBN may require a new billable request. If a hard stop leaves `.in-progress`, check that no process is still downloading and inspect the folder before removing the marker. Changed date ranges or symbol sets create separate downloads even if they overlap earlier requests.

## Research boundaries

The pilot makes no session or corporate action adjustments. Counts alone cannot establish calendar completeness. Check gaps, splits, symbol changes and historical membership before interpreting any results.

Include unexpected cross-market pairs alongside economically motivated ones. Apply the same sample size, uncertainty, multiple testing and stability checks to both. Compare each conditional probability with the baseline on the same eligible dates. Record unsuccessful experiments and validate chronologically. Original futures have a separate 2019–2021 direction check. All sources share 2022–2024 confirmation and a reserved January 2025 through November 2026 final period.

## Offline tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests simulate HTTP responses with synthetic DBN records and exercise the installed SDK and Parquet conversion. They use temporary folders and require no account.
