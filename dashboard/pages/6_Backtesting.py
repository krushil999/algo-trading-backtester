import pandas as pd
import streamlit as st

from common import (STRATEGIES, STRATEGY_LABELS, custom_strategies, equity_path, features_path, keep, load_csv, money, orders_path,
                    page_setup, predictions_path, require, show_chart, show_table, signal_path,
                    strategy_params, trades_path)
from core.backtest import run_backtest
from core.charts import equity_chart, signals_chart
from core.config import (BROKERAGE_PCT, INITIAL_CAPITAL, POSITION_SIZE_PCT, SLIPPAGE_PCT, STOP_LOSS_PCT,
                         TAKE_PROFIT_PCT)
from core.strategies import CustomRuleStrategy, evaluation_window, get_strategy

ticker = page_setup("6 · Backtesting", "Phase 10 · Backtrader engine with brokerage, slippage, sizing and risk rules")

if not (require(features_path(ticker), "03_feature_engineering.ipynb")
        and require(predictions_path(ticker), "06_signal_generation.ipynb")):
    st.stop()

custom = custom_strategies()          # saved on the Custom Strategy page, keyed custom:<name>
options = STRATEGIES + list(custom)

with st.form("backtest_form"):
    c1, c2, c3, c4 = st.columns(4)
    capital = c1.number_input("Starting capital", 1_000, 100_000_000, step=10_000,
                               key=keep("bt_capital", int(INITIAL_CAPITAL)))
    brokerage = c2.number_input("Brokerage % (per side)", 0.0, 2.0, step=0.01, format="%.2f",
                                 key=keep("bt_brokerage", BROKERAGE_PCT * 100))
    slippage = c3.number_input("Slippage %", 0.0, 2.0, step=0.01, format="%.2f", key=keep("bt_slippage", SLIPPAGE_PCT * 100))
    size = c4.slider("Position size (% of cash)", 10, 100, step=5, key=keep("bt_size", int(POSITION_SIZE_PCT)))
    c1, c2, c3, c4 = st.columns(4)
    use_sl = c1.toggle("Stop-loss", key=keep("bt_use_sl", STOP_LOSS_PCT is not None))
    sl = c2.number_input("Stop-loss %", 0.5, 50.0, step=0.5, key=keep("bt_sl", (STOP_LOSS_PCT or 0.05) * 100))
    use_tp = c3.toggle("Take-profit", key=keep("bt_use_tp", TAKE_PROFIT_PCT is not None))
    tp = c4.number_input("Take-profit %", 0.5, 200.0, step=0.5, key=keep("bt_tp", (TAKE_PROFIT_PCT or 0.15) * 100))
    chosen = st.multiselect("Strategies", options, format_func=STRATEGY_LABELS.get,
                            key=keep("bt_strategies", list(STRATEGIES), options=options))
    run = st.form_submit_button("Run backtest", type="primary")

if run:
    if not chosen:
        st.error("Pick at least one strategy.")
        st.stop()
    df = load_csv(features_path(ticker))
    start, end = evaluation_window(ticker)
    settings = dict(capital=float(capital), brokerage_pct=brokerage / 100, slippage_pct=slippage / 100,
                    position_size_pct=size, stop_loss_pct=sl / 100 if use_sl else None,
                    take_profit_pct=tp / 100 if use_tp else None)
    results = {}
    with st.spinner("Running Backtrader..."):
        for name in chosen:
            params = {} if name in custom else strategy_params().get(name, {})
            strategy = CustomRuleStrategy(custom[name]) if name in custom else get_strategy(name, **params)
            signals = strategy.run(df, start_date=start, end_date=end)
            results[name] = run_backtest(ticker, name, signals=signals, **settings)
            results[name]["signals"] = signals
            results[name]["params"] = params
    st.session_state["backtest"] = {"ticker": ticker, "settings": settings, "results": results}

state = st.session_state.get("backtest")
if state and state["ticker"] == ticker:
    results, capital_used = state["results"], state["settings"]["capital"]
    st.success("Showing the backtest you just ran. The **Results** page has the full metrics.")
else:
    st.info("Showing the saved backtest from notebook 08 (default settings). Press **Run backtest** to try your own.")
    if not all(equity_path(ticker, s).exists() for s in STRATEGIES):
        require(equity_path(ticker, "ml"), "08_backtesting.ipynb")
        st.stop()
    results = {s: {"equity": load_csv(equity_path(ticker, s)),
                   "trades": load_csv(trades_path(ticker, s), dates=False),
                   "orders": load_csv(orders_path(ticker, s)),
                   "signals": load_csv(signal_path(ticker, s))} for s in STRATEGIES}
    for r in results.values():
        r["summary"] = {"final_value": r["equity"]["value"].iloc[-1], "trades": len(r["trades"]),
                        "commission_paid": r["orders"]["commission"].sum()}
    capital_used = INITIAL_CAPITAL

PER_ROW = 5                           # metric tiles per row, so 13+ strategies stay readable
names = list(results)
for i in range(0, len(names), PER_ROW):
    for col, name in zip(st.columns(PER_ROW), names[i:i + PER_ROW]):
        final = results[name]["summary"]["final_value"]
        col.metric(STRATEGY_LABELS[name], money(ticker, final), f"{final / capital_used - 1:+.2%}")

show_chart(equity_chart({s: r["equity"] for s, r in results.items()}, capital_used, f"{ticker} - portfolio value"))

summary = pd.DataFrame({STRATEGY_LABELS[s]: {"Final value": r["summary"]["final_value"],
                                              "Return %": (r["summary"]["final_value"] / capital_used - 1) * 100,
                                              "Trades": r["summary"]["trades"],
                                              "Commission paid": r["summary"]["commission_paid"]}
                        for s, r in results.items()}).T
show_table(summary.round(2))

st.subheader("Trades and orders")
tabs = st.tabs([STRATEGY_LABELS[s] for s in results])
for tab, (name, r) in zip(tabs, results.items()):
    with tab:
        show_chart(signals_chart(r["signals"], r["orders"], f"{STRATEGY_LABELS[name]} - actual fills"))
        st.caption("Round-trip trades")
        show_table(r["trades"].round(2), hide_index=True)
        with st.expander("All orders"):
            show_table(r["orders"].round(4), hide_index=True)
