import streamlit as st

from common import (STRATEGIES, STRATEGY_LABELS, features_path, forget, keep, load_csv, page_setup, predictions_path,
                    require, show_chart, show_table, strategy_params)
from core.charts import signals_chart
from core.config import (BB_PERIOD, BB_STD, BUY_THRESHOLD, COMBINED_TREND, DONCHIAN_ENTRY, DONCHIAN_EXIT, EMA_FAST,
                         EMA_SLOW, MA_LONG, MA_SHORT, MACD_FAST, MACD_SIGNAL, MACD_SLOW, ML_MIN_CONFIDENCE,
                         MOMENTUM_LOOKBACK, RSI_OVERBOUGHT, RSI_OVERSOLD, RSI_PERIOD, SELL_THRESHOLD, STOCH_OVERBOUGHT,
                         STOCH_OVERSOLD, STOCH_PERIOD, STOCH_SMOOTH, TARGET_VOL, VOL_FILTER_QUANTILE)
from core.strategies import entries_and_exits, evaluation_window, get_strategy

ticker = page_setup("4 · Strategy Selection", "Phase 8–9 · tune a strategy and see its signals on the test window")

if not (require(features_path(ticker), "03_feature_engineering.ipynb")
        and require(predictions_path(ticker), "06_signal_generation.ipynb")):
    st.stop()

# strategy -> sliders as (param, label, min, max, step, default, widget key). Floats need float min/max/step.
ML_SLIDERS = lambda p: [("buy_threshold", "Buy if P(up) ≥", 0.50, 0.75, 0.01, BUY_THRESHOLD, f"ss_{p}_buy"),
                        ("sell_threshold", "Sell if P(up) ≤", 0.25, 0.50, 0.01, SELL_THRESHOLD, f"ss_{p}_sell")]
MA_SLIDERS = lambda p: [("short", "Short SMA (days)", 5, 100, 1, MA_SHORT, f"ss_{p}_short"),
                        ("long", "Long SMA (days)", 10, 250, 1, MA_LONG, f"ss_{p}_long")]
SLIDERS = {
    "buy_and_hold": [],
    "ma_crossover": MA_SLIDERS("ma"),
    "rsi": [("period", "RSI period", 5, 30, 1, RSI_PERIOD, "ss_rsi_period"),
            ("oversold", "Buy below (oversold)", 10, 45, 1, RSI_OVERSOLD, "ss_rsi_oversold"),
            ("overbought", "Sell above (overbought)", 55, 90, 1, RSI_OVERBOUGHT, "ss_rsi_overbought")],
    "ml": ML_SLIDERS("ml") + [("min_confidence", "Ignore signals with confidence below", 0.0, 0.5, 0.01,
                               ML_MIN_CONFIDENCE, "ss_ml_conf")],
    "macd": [("fast", "Fast EMA (days)", 5, 30, 1, MACD_FAST, "ss_macd_fast"),
             ("slow", "Slow EMA (days)", 10, 60, 1, MACD_SLOW, "ss_macd_slow"),
             ("signal", "Signal line (days)", 3, 20, 1, MACD_SIGNAL, "ss_macd_signal")],
    "bb_reversion": [("period", "Band period (days)", 10, 50, 1, BB_PERIOD, "ss_bb_reversion_period"),
                     ("n_std", "Band width (std devs)", 1.0, 3.5, 0.1, float(BB_STD), "ss_bb_reversion_n_std")],
    "breakout": [("entry", "Buy above the high of (days)", 10, 100, 1, DONCHIAN_ENTRY, "ss_breakout_entry"),
                 ("exit", "Sell below the low of (days)", 5, 50, 1, DONCHIAN_EXIT, "ss_breakout_exit")],
    "momentum": [("lookback", "Return measured over (days)", 20, 252, 1, MOMENTUM_LOOKBACK, "ss_momentum_lookback")],
    "stochastic": [("period", "%K period (days)", 5, 30, 1, STOCH_PERIOD, "ss_stochastic_period"),
                   ("smooth", "%D smoothing (days)", 1, 10, 1, STOCH_SMOOTH, "ss_stochastic_smooth"),
                   ("oversold", "Buy below (oversold)", 5, 40, 1, STOCH_OVERSOLD, "ss_stochastic_oversold"),
                   ("overbought", "Sell above (overbought)", 60, 95, 1, STOCH_OVERBOUGHT, "ss_stochastic_overbought")],
    "ema_crossover": [("fast", "Fast EMA (days)", 5, 50, 1, EMA_FAST, "ss_ema_crossover_fast"),
                      ("slow", "Slow EMA (days)", 10, 200, 1, EMA_SLOW, "ss_ema_crossover_slow")],
    "combined": ML_SLIDERS("combined") + [("trend", "Trend SMA (days)", 10, 200, 1, COMBINED_TREND,
                                           "ss_combined_trend")],
    "ma_vol_filter": MA_SLIDERS("ma_vol_filter") + [("quantile", "Stay out above this volatility quantile",
                                                     0.50, 0.95, 0.05, VOL_FILTER_QUANTILE, "ss_ma_vol_filter_quantile")],
    "ml_vol_sized": ML_SLIDERS("ml_vol_sized") + [("target_vol", "Target volatility (annual)", 0.05, 0.60, 0.01,
                                                   TARGET_VOL, "ss_ml_vol_sized_target_vol")],
}
CAPTIONS = {
    "buy_and_hold": "Buy on the first day and hold. This is the benchmark, so it has no settings.",
    "ma_crossover": "Buy when the short SMA crosses above the long SMA; sell when it crosses below.",
    "rsi": "Buy when RSI drops below the oversold level; sell when it rises above the overbought level.",
    "ml": "Uses the saved model's predicted probability of an up-day (notebook 06).",
    "macd": "Buy when the MACD line crosses above its signal line; sell when it crosses below.",
    "bb_reversion": "Buy when the close drops below the lower band; sell when it rises back above the middle band.",
    "breakout": "Buy when the close beats the highest high of the entry window; sell when it falls below the "
                "lowest low of the exit window.",
    "momentum": "Long while the return over the lookback is positive; out while it is negative.",
    "stochastic": "Buy when %K crosses above %D below the oversold level; sell when it crosses below %D above "
                  "the overbought level.",
    "ema_crossover": "Buy when the fast EMA crosses above the slow EMA; sell when it crosses below.",
    "combined": "Buy only when the model says up, the close is above the trend SMA and RSI is below 70; "
                "sell when the model says down or the close drops below the trend SMA.",
    "ma_vol_filter": "MA Crossover, but stays out (and exits) while 10-day volatility is above its rolling quantile.",
    "ml_vol_sized": "ML signals, with each new position scaled to the target volatility (between 0.1× and 1× "
                    "the normal size).",
}

name = st.radio("Strategy", STRATEGIES, format_func=STRATEGY_LABELS.get, horizontal=True,
                key=keep("ss_strategy", STRATEGIES[0], options=STRATEGIES))
saved = strategy_params().get(name, {})

params = {}
sliders = SLIDERS[name]
if sliders:
    cols = st.columns(len(sliders))
    for col, (param, label, lo, hi, step, default, key) in zip(cols, sliders):
        params[param] = col.slider(label, lo, hi, step=step, key=keep(key, saved.get(param, default)))
st.caption(CAPTIONS[name])

try:
    strategy = get_strategy(name, **params)
except ValueError as err:
    st.error(str(err))
    st.stop()

df = load_csv(features_path(ticker))
start, end = evaluation_window(ticker)
signals = strategy.run(df, start_date=start, end_date=end)
entries, _ = entries_and_exits(signals["position"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Buy signals", int((signals["signal"] == 1).sum()))
c2.metric("Sell signals", int((signals["signal"] == -1).sum()))
c3.metric("Trades entered", int(entries.sum()))
c4.metric("Time in market", f"{signals['position'].mean():.0%}")
show_chart(signals_chart(signals, title=f"{ticker} - {STRATEGY_LABELS[name]} · {start:%d %b %Y} → {end:%d %b %Y}"))


def describe(params: dict) -> str:
    """{'buy_threshold': 0.55, 'trend': 50} -> 'buy threshold 0.55, trend 50'."""
    if not params:
        return "notebook defaults"
    nice = lambda v: f"{round(v, 4):g}" if isinstance(v, float) else str(v)
    return ", ".join(f"{k.replace('_', ' ')} {nice(v)}" for k, v in params.items())


left, right = st.columns([1, 2])
with left:
    if st.button("Use these settings in the backtest", type="primary", disabled=not sliders):
        strategy_params()[name] = params
        st.success("Saved for this session. The Backtesting page will use them.")
    if st.button("Reset to notebook defaults", disabled=not sliders):
        strategy_params().pop(name, None)
        for *_, key in sliders:
            forget(key)
        st.rerun()
with right:
    st.caption("Settings the Backtesting page will use:")
    st.markdown("  \n".join(f"**{STRATEGY_LABELS[s]}**: {describe(strategy_params().get(s))}" for s in STRATEGIES))

with st.expander("Signal table"):
    show_table(signals[signals["signal"] != 0], hide_index=True)
