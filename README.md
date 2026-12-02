# Algorithmic Trading Strategy Backtester with ML Signal Generation

Capstone project: **Krushil · Varun · Fenil · Vraj · Shubham**

An end-to-end research pipeline. It downloads market data, engineers technical-indicator features, trains ML models to predict next-day direction, turns predictions into trading signals, runs thirteen strategies (plus any you build in the dashboard) through a **Backtrader** engine with realistic costs, evaluates them with standard metrics (cross-checked against **QuantStats**), and presents everything in a **Streamlit** dashboard.

This covers **Phases 1–13** of the 16-phase roadmap. Phases 14–16 (testing, docs, deployment) are next.

---

## 1 · Setup

```bash
cd algo-trading-backtester
python -m venv venv
venv\Scripts\activate            # Windows      (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
jupyter lab                      # or: jupyter notebook, or open the folder in VS Code
```

Open `notebooks/00_config.ipynb` and run it. The last table lists every library and flags any that are **MISSING**.

## 2 · Run the project

**Option A: one notebook at a time (recommended the first time).** Open each notebook in `notebooks/` in order and use **Run → Run All Cells**. Read the tables and charts as you go.

**Option B: everything at once.** Run `notebooks/run_all.ipynb`. It executes notebooks 01 → 10 and saves each one with its outputs (about 5 minutes).

Then start the dashboard from `notebooks/11_dashboard.ipynb`, or from a terminal in the project folder:

```bash
streamlit run dashboard/app.py          # opens http://localhost:8501
```

## 3 · The notebooks

| Notebook | Phase | Owner | What it does |
|---|---|---|---|
| `00_config` | 1–2 | all | **Every setting** (tickers, dates, windows, thresholds, costs) + environment check |
| `01_data_collection` | 3 | Vraj | Daily OHLCV from Yahoo Finance for AAPL, TSLA, RELIANCE.NS, TCS.NS, BTC-USD (2022–2025) |
| `02_preprocessing` | 4 | Vraj | Dates, numeric types, duplicates, missing values, invalid bars, with a report of what was removed |
| `03_feature_engineering` | 5 | Krushil | 8 indicator families written as pandas formulas, cross-checked against the `ta` library; scale-free ML features; target |
| `04_eda` | 6 | Krushil | Correlation matrix, class balance, distributions, price & volume, feature–target correlation |
| `05_model_training` | 7 | Krushil | LR / RF / Extra Trees / XGBoost / CatBoost / soft-voting ensemble; chronological 80/20 split; 5-fold TimeSeriesSplit CV; confusion matrix; feature importance |
| `06_signal_generation` | 8 | Fenil | P(up) → Buy / Sell / Hold with confidence; threshold sensitivity |
| `07_strategy_development` | 9 | Fenil | Buy & Hold, MA Crossover, RSI, ML, MACD, Bollinger Reversion, Donchian Breakout, Momentum, Stochastic, EMA Crossover, Combined (ML + Trend + RSI), MA Crossover + Vol Filter, ML (Vol-Sized) on one common interface; rule-builder custom strategies; signal charts |
| `08_backtesting` | 10 | Shubham | Backtrader: brokerage, slippage, position sizing, stop-loss/take-profit, trade log; checked against a hand calculation; cost and risk-rule sensitivity |
| `09_performance_evaluation` | 11 | Shubham | Return, CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, win rate, profit factor; vs Buy & Hold; ranking; QuantStats cross-check and HTML tear-sheets |
| `10_visualisation` | 12 | Varun | Interactive Plotly charts (also used by the dashboard) + slide-ready PNG summaries |
| `11_dashboard` | 13 | Varun | Checks the dashboard code, then launches/stops the Streamlit app |
| `run_all` | — | — | Runs 01 → 10 in order and saves the outputs |

**To change something:** edit the value in `00_config` (or the function in its notebook), then re-run from that phase onwards. Each notebook starts with `%run ./00_config.ipynb`, so settings are never duplicated.

## 4 · How the dashboard shares code with the notebooks

Code cells that start with `#| export` are copied by the notebook's **last cell** (`export_notebook(...)`) into `dashboard/core/<module>.py`. The dashboard imports those files, so **notebooks and dashboard always run the same code**.

- Edit an exported cell → **save the notebook (Ctrl+S)** → run its last cell → refresh the dashboard.
- Don't edit `dashboard/core/` by hand; it is overwritten on the next export.
- `11_dashboard.ipynb` shows a table of any module that is out of date.

## 5 · Project structure

```
algo-trading-backtester/
├── notebooks/              00-11 + run_all  (the source of truth)
├── dashboard/
│   ├── app.py              home page
│   ├── common.py           sidebar, caching, chart helpers
│   ├── pages/              1_Data_Downloader ... 7_Results
│   └── core/               AUTO-GENERATED from the notebooks
├── data/
│   ├── raw/                <TICKER>.csv, DATA_SOURCE.json
│   ├── processed/          <TICKER>_clean.csv, <TICKER>_features.csv
│   └── signals/            <TICKER>_ml_predictions.csv, <TICKER>_<strategy>_signals.csv
├── models/                 <TICKER>_best_model.pkl
├── reports/
│   ├── eda/ models/ strategies/
│   ├── backtests/          equity, trades, orders per ticker x strategy + summary
│   ├── performance/        metrics_all.csv, strategy_ranking.csv, performance_report.html, quantstats/*.html
│   └── figures/            interactive HTML charts + <TICKER>_summary.png for slides
└── requirements.txt
```

## 6 · Key design decisions (useful for the viva)

- **No look-ahead bias anywhere.** The train/test split is chronological. A signal decided at day *t*'s close fills at day *t+1*'s open. Indicators only use past data.
- **Honest model selection.** The best model is chosen by cross-validation inside the training period. The test set is used only once, for the final score.
- **Scale-free features.** The models see returns and ratios (e.g. close ÷ SMA20), not raw prices, so the same model logic works for a ₹1,400 stock and a $90,000 coin.
- **Class-balanced models.** This fixed the earlier issue of Logistic Regression predicting only one class.
- **Fair comparison.** All strategies trade the same test window, with the same costs, sizing and engine. Rule-based strategies carry in a position that was already open before the window started.
- **Realistic costs.** 0.10 % brokerage per side and 0.05 % slippage. Notebook 08 shows how fast returns fall as costs rise.
- **Verified numbers.** Indicators match the `ta` library, the Backtrader result matches a hand calculation to the cent, and Sharpe, Sortino, max drawdown and volatility match QuantStats.
- **Each ticker is in its own currency** (RELIANCE and TCS in ₹, the rest in $). Compare strategies within a ticker, or use percentages across tickers.

## 7 · Troubleshooting

| Problem | Fix |
|---|---|
| `Download failed` in notebook 01 | Yahoo Finance must be reachable. Retry later if rate-limited (`pip install -U yfinance` often helps) |
| `... not found - run the earlier notebook first` | Run the notebooks in order (or `run_all`) |
| XGBoost is skipped | `pip install xgboost`. The project works without it |
| CatBoost is skipped | `pip install catboost`. The project works without it |
| QuantStats report fails | Optional; the metrics are computed by our own code anyway. Try `pip install -U quantstats` |
| Dashboard shows old behaviour after editing a notebook | Save the notebook, run its last cell (export), refresh the browser |
| Warning about **fake test prices** | `OFFLINE_DEMO` was on in notebook 01. Set it to `False` and re-run everything |
