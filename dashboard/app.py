"""Home page of the Streamlit dashboard.

Run from the project folder:   streamlit run dashboard/app.py
"""
import pandas as pd
import streamlit as st

from common import (MODEL_REPORTS_DIR, PERFORMANCE_DIR, STRATEGIES, TICKERS, equity_path,
                    features_path, load_csv, model_path, page_setup, predictions_path, raw_path,
                    show_table, signal_path)

ticker = page_setup("Algorithmic Trading Strategy Backtester",
                    "ML signal generation + realistic backtesting · Capstone project")

st.markdown(
    "This dashboard runs on the files produced by the notebooks in `notebooks/`. "
    "Pick a ticker in the sidebar, then work through the pages in order:")

c1, c2, c3 = st.columns(3)
c1.markdown("**1 · Data Downloader**  \nBrowse the stored prices or fetch fresh data.")
c1.markdown("**2 · Feature Engineering**  \nIndicators on the chart, plus the EDA charts.")
c1.markdown("**3 · Train Model**  \nModel accuracy, or retrain with other settings.")
c2.markdown("**4 · Strategy Selection**  \nTune any of the 13 strategies and see the signals.")
c2.markdown("**5 · Custom Strategy**  \nBuild your own buy and sell rules from the indicators.")
c3.markdown("**6 · Backtesting**  \nSet capital, brokerage, slippage and risk rules, then run.")
c3.markdown("**7 · Results**  \nEquity, drawdown, Sharpe, win rate, side by side.")

st.subheader("Pipeline status")
st.caption("Each tick means that phase's output file exists. A missing one means its notebook still needs to run.")
rows = []
for t in TICKERS:
    rows.append({
        "Ticker": t,
        "Data (01)": raw_path(t).exists(),
        "Features (03)": features_path(t).exists(),
        "Model (05)": model_path(t).exists(),
        "ML signals (06)": predictions_path(t).exists(),
        "Strategies (07)": all(signal_path(t, s).exists() for s in STRATEGIES),
        "Backtests (08)": all(equity_path(t, s).exists() for s in STRATEGIES),
    })
status = pd.DataFrame(rows).set_index("Ticker")
show_table(status.replace({True: "✓", False: "—"}))

if (PERFORMANCE_DIR / "strategy_ranking.csv").exists():
    st.subheader("Overall ranking across all tickers")
    st.caption("From notebook 09: average Sharpe rank per strategy (1 = best), over the test period.")
    show_table(load_csv(PERFORMANCE_DIR / "strategy_ranking.csv", dates=False).set_index("Strategy"))

if (MODEL_REPORTS_DIR / "model_summary.csv").exists():
    st.subheader("Best model per ticker")
    show_table(load_csv(MODEL_REPORTS_DIR / "model_summary.csv", dates=False).set_index("Ticker"))
