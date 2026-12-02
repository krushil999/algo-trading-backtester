import pandas as pd
import streamlit as st

from common import features_path, keep, load_csv, page_setup, require, show_chart, show_table
from core.charts import indicator_chart, price_chart
from core.config import EDA_DIR, MODEL_FEATURES

ticker = page_setup("2 · Feature Engineering", "Phase 5–6 · the 8 indicator families, ML features and EDA")

if not require(features_path(ticker), "03_feature_engineering.ipynb"):
    st.stop()
df = load_csv(features_path(ticker))

c1, c2, c3 = st.columns([2, 1, 1])
overlays = c1.multiselect("Moving averages", ["SMA_20", "SMA_50", "EMA_12", "EMA_26"],
                          key=keep("fe_overlays", ["SMA_20", "SMA_50"]))
bands = c2.toggle("Bollinger Bands", key=keep("fe_bands", True))
period = c3.selectbox("Show", ["Last 3 months", "Last 6 months", "Last 12 months", "All"],
                      key=keep("fe_period", "Last 12 months"))
days = {"Last 3 months": 91, "Last 6 months": 182, "Last 12 months": 365}.get(period)
view = df if days is None else df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=days)]

show_chart(price_chart(view, overlays=overlays, bands=bands, title=f"{ticker} - price and indicators"))
left, right = st.columns(2)
with left:
    show_chart(indicator_chart(view, "rsi"))
with right:
    show_chart(indicator_chart(view, "macd"))

st.subheader("Feature table")
st.caption(f"{len(df):,} rows · {len(MODEL_FEATURES)} scale-free features go into the models · "
           "Target = 1 if tomorrow's close is higher.")
cols = st.multiselect("Columns", list(df.columns),
                      key=keep("fe_columns", ["Date", "Close", "rsi", "MACD", "close_to_sma20", "bb_position",
                                              "atr_pct", "Target"], options=list(df.columns)))
show_table(df[cols].sort_values("Date", ascending=False), hide_index=True)

st.subheader("Exploratory data analysis")
eda = EDA_DIR / ticker
images = [("Correlation matrix", "correlation_matrix.png"), ("Class balance", "class_balance.png"),
          ("Distributions", "distributions.png"), ("Price & volume", "price_volume.png")]
if not (eda / images[0][1]).exists():
    st.info("Run **notebooks/04_eda.ipynb** to create the EDA charts.", icon="ℹ️")
else:
    tabs = st.tabs([name for name, _ in images])
    for tab, (_, file) in zip(tabs, images):
        with tab:
            if (eda / file).exists():
                st.image(str(eda / file))
