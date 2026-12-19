# autoforecast

Explainable automatic time-series forecasting. Give it a series; it profiles it, tunes and backtests five model
families plus naive benchmarks, picks the winner with a leakage-free rolling-origin protocol, forecasts with
calibrated prediction intervals, and writes a report that explains every decision.

Families: **regularised linear** (Ridge / Lasso / Elastic Net), **LightGBM**, **SARIMA** (statsforecast),
**Prophet**, **LSTM** (PyTorch, optional). Baselines: naive and seasonal naive.

```python
import pandas as pd
from autoforecast import AutoForecaster, Config

res = AutoForecaster(Config(horizon=14, speed="balanced")).fit(df, date_col="date", value_col="value")
print(res.summary())
res.forecast          # forecast + 80% / 95% intervals
res.leaderboard       # every model, selection and test scores
res.save_report("out")  # report.md, figures/, forecast.csv, leaderboard.csv, decisions.json
```

If a timestamp repeats (e.g. one row per transaction) you must say how to combine rows: `Config(agg="sum")`.

## How a run works
1. **Data**: regular grid, gaps filled (zero for summed non-negative data, else interpolation), possibly unfinished last period dropped, old regime cut.
2. **Profile** (design window only, no test leakage): transform (Guerrero), seasonal periods (STL/MSTL strength, periodogram test for extra periods), intermittency, outliers (flagged only).
3. **Tune** each family on the oldest windows, **select** on the next windows, **report** on the newest untouched windows. Metric: MASE.
4. Ties go to the simpler model. A mean of the top 3 is also a candidate.
5. **Intervals**: normalised split-conformal, coverage checked on the test windows.

## Speed
`speed="fast" | "balanced" | "thorough"` scales windows, tuning trials, epochs and seeds. `time_budget_s` stops starting new
families (cheapest first). `models=[...]` restricts families. Typical wall time on 2 cores: 10–25 s (fast, 900 daily points), ~2 min (balanced, 2,800 points, LSTM is the slowest part).

## Install
```
pip install -e .            # everything, including PyTorch (LSTM)
pip install -e .[dev]       # + pytest and JupyterLab for the tutorial notebook
```
On a CPU-only server (e.g. Azure) install the small CPU wheel *before* the package:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -e .`.
If PyTorch cannot be imported for some reason, the LSTM family is skipped and the report says so.

## Reading data
`autoforecast.db_tools.MySQLtools(csv_path, table_name="data", **read_csv_kwargs)` loads a CSV into an in-memory SQLite table so you can
aggregate with SQL (`read_mysql_df(query)` returns a DataFrame; queries use the SQLite dialect). Excel files are read with
`pd.read_excel(...)` (needs `openpyxl`, installed with the package).

## Not in this version
External variables, hierarchical/multiple series, web UI.
