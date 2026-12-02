"""Shared helpers for every dashboard page: page setup, sidebar, cached loading, chart display.

The trading logic itself lives in dashboard/core/, which is generated from the notebooks
(see notebooks/00_config.ipynb, section 6). This file only handles the Streamlit side.
"""
import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from core.config import (DATA_DIR, DATA_SOURCE_FILE, INITIAL_CAPITAL, MODEL_REPORTS_DIR,  # noqa: E402,F401
                         PERFORMANCE_DIR, STRATEGIES, STRATEGY_COLORS, STRATEGY_LABELS, TICKERS, CURRENCY,
                         data_source, equity_path, features_path, model_path, orders_path, predictions_path,
                         raw_path, signal_path, trades_path)

DEFAULT_TICKER = "TSLA" if "TSLA" in TICKERS else TICKERS[0]
CUSTOM_STRATEGIES_FILE = DATA_DIR / "custom_strategies.json"
CUSTOM_PALETTE = ["#1B9E77", "#E7298A", "#66A61E", "#7570B3", "#E6AB02", "#A6761D"]


def custom_strategies() -> dict:
    """Saved rule-builder strategies as {"custom:<name>": spec}. Each one also gets a label and a colour
    in STRATEGY_LABELS / STRATEGY_COLORS, so tables and charts treat it like a built-in strategy."""
    try:
        specs = json.loads(CUSTOM_STRATEGIES_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        specs = []
    out = {}
    for i, spec in enumerate(specs):
        key = f"custom:{spec['name']}"
        out[key] = spec
        STRATEGY_LABELS.setdefault(key, spec["name"])
        STRATEGY_COLORS.setdefault(key, CUSTOM_PALETTE[i % len(CUSTOM_PALETTE)])
    return out


def save_custom_strategies(specs: list) -> None:
    """Write the list of rule specs; the file is removed when the list is empty."""
    if specs:
        CUSTOM_STRATEGIES_FILE.write_text(json.dumps(specs, indent=2), encoding="utf-8")
    else:
        CUSTOM_STRATEGIES_FILE.unlink(missing_ok=True)


def page_setup(title: str, subtitle: str = "") -> str:
    """Call first on every page. Returns the ticker chosen in the sidebar."""
    st.set_page_config(page_title=f"{title} · Algo Trading Backtester", page_icon="📈", layout="wide")
    # Streamlit forgets a widget's value when you switch to a page that doesn't show it. Copying the
    # kept values back into session state at the top of every page stops that clean-up.
    for k in [k for k in st.session_state if str(k).startswith(KEEP)]:
        st.session_state[k] = st.session_state[k]
    custom_strategies()                       # registers labels/colours for saved custom strategies
    ticker = sidebar()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    if data_source().get("source") == "synthetic":
        st.warning("These results use **fake test prices** (OFFLINE_DEMO in notebook 01). "
                   "Run notebook 01 with internet access before presenting anything.", icon="⚠️")
    return ticker


KEEP = "keep_"


def keep(name: str, default, options=None) -> str:
    """Widget key whose value survives switching pages. Pass it as key=..., with no value/default
    argument on the widget. `options` drops a kept value that is no longer valid."""
    k = KEEP + name
    if k in st.session_state and options is not None:
        v = st.session_state[k]
        ok = set(v) <= set(options) if isinstance(v, list) else v in options
        if not ok:
            del st.session_state[k]
    if k not in st.session_state:
        st.session_state[k] = default
    return k


def forget(prefix: str) -> None:
    """Reset kept widgets whose name starts with `prefix` back to their defaults."""
    for k in [k for k in st.session_state if str(k).startswith(KEEP + prefix)]:
        del st.session_state[k]


def sidebar() -> str:
    if "selected_ticker" not in st.session_state:
        st.session_state["selected_ticker"] = DEFAULT_TICKER
    with st.sidebar:
        st.markdown("### Algo Trading Backtester")
        st.caption("Krushil - Varun - Fenil - Vraj")
        current = st.session_state["selected_ticker"]
        ticker = st.selectbox("Ticker", TICKERS, index=TICKERS.index(current) if current in TICKERS else 0)
        st.session_state["selected_ticker"] = ticker
        src = data_source()
        start, end = src.get("custom_ranges", {}).get(ticker, (src.get("start", "?"), src.get("end", "?")))
        st.caption(f"Data: {src.get('source', 'unknown')} · {start} → {end}")
    return ticker


def require(path: Path, notebook: str) -> bool:
    """Show a friendly message and return False if a pipeline output is missing."""
    if Path(path).exists():
        return True
    st.info(f"`{Path(path).name}` not found. Run **notebooks/{notebook}** first.", icon="ℹ️")
    return False


@st.cache_data(show_spinner=False)
def _read(path: str, mtime: float, dates: bool) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"] if dates else None)


def load_csv(path: Path, dates: bool = True) -> pd.DataFrame:
    """Cached CSV read that refreshes automatically when a notebook rewrites the file."""
    path = Path(path)
    return _read(str(path), path.stat().st_mtime, dates)


def money(ticker: str, value: float) -> str:
    return f"{CURRENCY.get(ticker, '')}{value:,.0f}"


def _new_width_api(fn) -> bool:
    """Streamlit >= 1.4x uses width="stretch"; older versions use use_container_width=True."""
    try:
        param = inspect.signature(fn).parameters.get("width")
        return param is not None and isinstance(param.default, str)
    except (TypeError, ValueError):
        return False


def show_chart(fig, key: str = None) -> None:
    if _new_width_api(st.plotly_chart):
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_table(df: pd.DataFrame, **kw) -> None:
    if _new_width_api(st.dataframe):
        st.dataframe(df, width="stretch", **kw)
    else:
        st.dataframe(df, use_container_width=True, **kw)


def strategy_params() -> dict:
    """Strategy settings chosen on the Strategy Selection page ({} = notebook defaults)."""
    return st.session_state.setdefault("strategy_params", {})


MIN_FEATURE_ROWS = 250   # enough for the 80/20 split and 5-fold time-series CV


def use_fetched_data(ticker: str, raw: pd.DataFrame, clean: pd.DataFrame, start, end, progress=None) -> None:
    """Make fetched prices the project data for `ticker`: overwrite its files, then rebuild
    features, model, ML signals, strategy signals and backtests, as notebooks 01-08 do."""
    from core.config import clean_path
    from core.features import build_feature_table
    from core.models import train_ticker
    from core.signals import generate_ml_signals
    from core.strategies import run_strategy
    from core.backtest import run_backtest

    features = build_feature_table(clean, ticker)
    if len(features) < MIN_FEATURE_ROWS:
        raise ValueError(f"Only {len(features)} usable rows after indicator warm-up; pick a range with at "
                         f"least {MIN_FEATURE_ROWS} (about a year of trading days).")
    step = progress or (lambda msg: None)
    step("Saving prices and features")
    raw.to_csv(raw_path(ticker), index=False)
    clean.to_csv(clean_path(ticker), index=False)
    features.to_csv(features_path(ticker), index=False)
    step("Training models")
    train_ticker(ticker, save=True)
    step("Generating ML signals")
    generate_ml_signals(ticker, save=True)
    step("Running strategies and backtests")
    for s in STRATEGIES:
        run_backtest(ticker, s, signals=run_strategy(ticker, s, save=True), save=True)

    src = data_source()
    src.setdefault("custom_ranges", {})[ticker] = [str(start), str(end)]
    DATA_SOURCE_FILE.write_text(json.dumps(src, indent=2))
    st.session_state.pop("backtest", None)       # an old in-memory backtest would be for the old range
