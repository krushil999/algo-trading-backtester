import streamlit as st

from common import (STRATEGIES, STRATEGY_LABELS, custom_strategies, features_path, forget, keep, load_csv, page_setup,
                    predictions_path, require, save_custom_strategies, show_chart, show_table)
from core.charts import signals_chart
from core.strategies import (CUSTOM_INDICATORS, CUSTOM_OPERATORS, MAX_CUSTOM_RULES, CustomRuleStrategy,
                             entries_and_exits, evaluation_window, validate_custom_spec)

ticker = page_setup("5 · Custom Strategy", "Build your own buy and sell rules from the indicators, no code needed")

if not (require(features_path(ticker), "03_feature_engineering.ipynb")
        and require(predictions_path(ticker), "06_signal_generation.ipynb")):
    st.stop()

NAMES = {"Close": "Close price", "SMA_20": "SMA 20", "SMA_50": "SMA 50", "EMA_12": "EMA 12", "EMA_26": "EMA 26",
         "MACD": "MACD", "MACD_signal": "MACD signal line", "MACD_hist": "MACD histogram", "rsi": "RSI",
         "stoch_k": "Stochastic %K", "stoch_d": "Stochastic %D", "BB_upper": "Bollinger upper",
         "BB_mid": "Bollinger middle", "BB_lower": "Bollinger lower", "ATR": "ATR",
         "return_5d": "5-day return", "return_10d": "10-day return", "volatility_10d": "10-day volatility",
         "prob_up": "ML P(up)"}
# First condition of each side starts as the classic RSI rule; extra conditions start as "close above SMA 50".
FIRST = {"buy": ("rsi", "crosses above", 30.0), "sell": ("rsi", ">", 70.0)}

st.markdown("Each condition compares an indicator with a number or with another indicator. The strategy "
            "**buys** when the buy conditions hold and **sells** when the sell conditions hold. Returns and "
            "volatility are fractions (0.05 = 5 %); ML P(up) is between 0 and 1.")

name = st.text_input("Strategy name", key=keep("cs_name", ""), placeholder="e.g. RSI bounce")


def rule_editor(side: str):
    st.subheader(f"{side.capitalize()} rules")
    c1, c2 = st.columns([1, 3])
    n = c1.number_input("Conditions", 1, MAX_CUSTOM_RULES, step=1, key=keep(f"cs_{side}_n", 1))
    mode = c2.radio("Combine with", ["all", "any"], horizontal=True, key=keep(f"cs_{side}_mode", "all"),
                    format_func={"all": "AND (all must hold)", "any": "OR (any one is enough)"}.get)
    rules = []
    for i in range(int(n)):
        left, op, value = FIRST[side] if i == 0 else ("Close", ">", 0.0)
        a, b, c, d = st.columns([3, 2, 2, 3])
        rule = {"left": a.selectbox(f"Indicator {i + 1}", CUSTOM_INDICATORS, format_func=NAMES.get,
                                    key=keep(f"cs_{side}_{i}_left", left)),
                "op": b.selectbox("Operator", CUSTOM_OPERATORS, key=keep(f"cs_{side}_{i}_op", op))}
        kind = c.selectbox("Compare with", ["Number", "Indicator"],
                           key=keep(f"cs_{side}_{i}_kind", "Number" if i == 0 else "Indicator"))
        if kind == "Number":
            rule["right"] = float(d.number_input("Value", step=1.0, format="%.4g",
                                                 key=keep(f"cs_{side}_{i}_value", value)))
        else:
            rule["right"] = d.selectbox("Other indicator", CUSTOM_INDICATORS, format_func=NAMES.get,
                                        key=keep(f"cs_{side}_{i}_other", "SMA_50"))
        rules.append(rule)
    return rules, mode


buy, buy_mode = rule_editor("buy")
sell, sell_mode = rule_editor("sell")
spec = {"name": name.strip(), "buy": buy, "buy_mode": buy_mode, "sell": sell, "sell_mode": sell_mode}


def describe(rules: list, mode: str) -> str:
    text = lambda r: f"{NAMES.get(r['left'], r['left'])} {r['op']} " + \
        (NAMES.get(r["right"], r["right"]) if isinstance(r["right"], str) else f"{r['right']:g}")
    return f" {'and' if mode == 'all' else 'or'} ".join(text(r) for r in rules)


st.subheader("Preview")
problems = [p for p in validate_custom_spec(spec) if "name" not in p]
if problems:
    for p in problems:
        st.error(p)
    st.stop()
strategy = CustomRuleStrategy({**spec, "name": spec["name"] or "Preview"})
df = load_csv(features_path(ticker))
start, end = evaluation_window(ticker)
signals = strategy.run(df, start_date=start, end_date=end)
entries, _ = entries_and_exits(signals["position"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Buy signals", int((signals["signal"] == 1).sum()))
c2.metric("Sell signals", int((signals["signal"] == -1).sum()))
c3.metric("Trades entered", int(entries.sum()))
c4.metric("Time in market", f"{signals['position'].mean():.0%}")
show_chart(signals_chart(signals, title=f"{ticker} - {strategy.label} · {start:%d %b %Y} → {end:%d %b %Y}"))
st.caption(f"**Buy** when {describe(buy, buy_mode)}.  \n**Sell** when {describe(sell, sell_mode)}.")

saved = custom_strategies()
if st.button("Save strategy", type="primary"):
    taken = {STRATEGY_LABELS[s].lower() for s in STRATEGIES} | {s["name"].lower() for s in saved.values()}
    if not spec["name"]:
        st.error("Give the strategy a name before saving it.")
    elif spec["name"].lower() in taken:
        st.error(f"There is already a strategy called “{spec['name']}”. Pick another name.")
    else:
        save_custom_strategies(list(saved.values()) + [spec])
        forget("cs_name")
        st.session_state["cs_saved"] = spec["name"]
        st.rerun()
if st.session_state.pop("cs_saved", None):
    st.success("Saved. It is now listed in the Strategies box on the Backtesting page.")

if saved:
    st.subheader("Saved strategies")
    for key, s in saved.items():
        a, b = st.columns([5, 1])
        a.markdown(f"**{s['name']}**  \nBuy when {describe(s['buy'], s.get('buy_mode', 'all'))}.  \n"
                   f"Sell when {describe(s['sell'], s.get('sell_mode', 'all'))}.")
        if b.button("Delete", key=f"cs_delete_{key}"):
            save_custom_strategies([v for k, v in saved.items() if k != key])
            st.rerun()

with st.expander("Signal table"):
    show_table(signals[signals["signal"] != 0], hide_index=True)
