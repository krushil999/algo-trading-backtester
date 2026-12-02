import pandas as pd
import streamlit as st

from common import (INITIAL_CAPITAL, PERFORMANCE_DIR, STRATEGIES, STRATEGY_LABELS, equity_path, keep, load_csv,
                    page_setup, require, show_chart, show_table, trades_path)
from core.charts import drawdown_chart, equity_chart, metric_bar_chart, monthly_returns_heatmap, trade_returns_chart
from core.metrics import compute_metrics

ticker = page_setup("7 · Results", "Phase 11 · performance metrics, compared side by side")

state = st.session_state.get("backtest")
if state and state["ticker"] == ticker:
    results = state["results"]
    capital = state["settings"]["capital"]
    st.caption("Source: the backtest you ran on the Backtesting page.")
else:
    if not all(equity_path(ticker, s).exists() for s in STRATEGIES):
        require(equity_path(ticker, "ml"), "08_backtesting.ipynb")
        st.stop()
    results = {s: {"equity": load_csv(equity_path(ticker, s)),
                   "trades": load_csv(trades_path(ticker, s), dates=False)} for s in STRATEGIES}
    capital = INITIAL_CAPITAL
    st.caption("Source: the saved backtest from notebook 08. Run your own on the Backtesting page.")

metrics = pd.DataFrame({STRATEGY_LABELS[s]: compute_metrics(r["equity"], r["trades"], ticker)
                        for s, r in results.items()}).T

best = metrics["Sharpe"].astype(float).idxmax()
b = metrics.loc[best]
st.subheader(f"Best risk-adjusted: {best}")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total return", f"{b['Total return %']:.2f}%")
c2.metric("Sharpe", f"{b['Sharpe']:.2f}")
c3.metric("Max drawdown", f"{b['Max drawdown %']:.2f}%")
c4.metric("Win rate", "—" if pd.isna(b["Win rate %"]) else f"{b['Win rate %']:.0f}%")
c5.metric("Trades", int(b["Trades"]))

cols = ["Total return %", "CAGR %", "Volatility %", "Sharpe", "Sortino", "Max drawdown %", "Calmar",
        "Win rate %", "Profit factor", "Trades", "Exposure %", "Final value"]
show_table(metrics[cols].astype(float).round(2))
st.download_button("Download metrics (CSV)", metrics[cols].to_csv().encode(), f"{ticker}_metrics.csv", "text/csv")

left, right = st.columns(2)
with left:
    metric = st.selectbox("Compare on", ["Sharpe", "Total return %", "Sortino", "Max drawdown %", "Calmar",
                                         "Win rate %", "Volatility %"], key=keep("rs_metric", "Sharpe"))
    show_chart(metric_bar_chart(metrics, metric, f"{ticker} - {metric}"))
with right:
    show_chart(drawdown_chart({s: r["equity"] for s, r in results.items()}, f"{ticker} - drawdown"))

show_chart(equity_chart({s: r["equity"] for s, r in results.items()}, capital, f"{ticker} - portfolio value"))

st.subheader("One strategy in detail")
pick = st.selectbox("Strategy", list(results), format_func=STRATEGY_LABELS.get,
                    key=keep("rs_pick", "ml" if "ml" in results else list(results)[0], options=list(results)))
show_chart(monthly_returns_heatmap(results[pick]["equity"], f"{STRATEGY_LABELS[pick]} - monthly returns %"))
if len(results[pick]["trades"]):
    show_chart(trade_returns_chart(results[pick]["trades"], f"{STRATEGY_LABELS[pick]} - return per trade %"))

if (PERFORMANCE_DIR / "metrics_all.csv").exists():
    st.subheader("All tickers (saved results, notebook 09)")
    allm = load_csv(PERFORMANCE_DIR / "metrics_all.csv", dates=False)
    pivot = allm.pivot(index="Strategy", columns="Ticker", values="Sharpe").reindex(
        [STRATEGY_LABELS[s] for s in STRATEGIES])
    st.caption("Sharpe ratio by strategy and ticker")
    show_table(pivot.round(2))
