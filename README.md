# MarketRegularities

We want to measure how often a market outcome occurs after an observable condition and compare that frequency with the baseline over the same eligible dates. The first proposed question is whether information available before a Nasdaq session helps predict a close above that session's open.

This first step collects historical bars. The three stocks in [config/daily.toml](config/daily.toml) are a small download test. The Nasdaq instrument, session definition and research universe remain open decisions.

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

To change symbols or dates, edit the TOML file or supply `--config config/my-request.local` to each command. Use unquoted ISO dates, an explicit list of raw symbols and either `ohlcv-1d` or `ohlcv-1h`. One configuration produces one multi-symbol [historical request](https://databento.com/docs/api-historical/timeseries/timeseries-get-range).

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

[Databento daily bars](https://databento.com/docs/schemas/ohlcv) follow UTC dates. The pilot makes no session or corporate action adjustments. Counts alone cannot establish calendar completeness. Before research, define the target instrument, session, decision time and data availability. Check duplicates, gaps, splits, symbol changes and historical membership.

Start with descriptive conditional probabilities. Record unsuccessful experiments, account for multiple testing, validate chronologically and reserve a final untouched period. Choose the dates after checking coverage. Feature generation, models and trading are outside this first step.

## Offline tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests simulate HTTP responses with synthetic DBN records and exercise the installed SDK and Parquet conversion. They use temporary folders and require no account.
