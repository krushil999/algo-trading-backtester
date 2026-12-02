import datetime as dt

import streamlit as st

from common import TICKERS, keep, load_csv, page_setup, raw_path, require, show_chart, show_table, use_fetched_data
from core.charts import price_chart
from core.data import download_ticker
from core.preprocess import clean_ohlcv

ticker = page_setup("1 · Data Downloader", "Phase 3–4 · daily OHLCV from Yahoo Finance")

tab_stored, tab_fresh = st.tabs(["Stored project data", "Fetch fresh data"])

with tab_stored:
    if require(raw_path(ticker), "01_data_collection.ipynb"):
        df = load_csv(raw_path(ticker))
        lo, hi = df["Date"].min().date(), df["Date"].max().date()
        k = keep(f"dl_range_{ticker}", (lo, hi))
        if not (lo <= st.session_state[k][0] <= st.session_state[k][1] <= hi):   # data was replaced
            st.session_state[k] = (lo, hi)
        start, end = st.slider("Date range", min_value=lo, max_value=hi, key=k, format="YYYY-MM-DD")
        view = df[(df["Date"].dt.date >= start) & (df["Date"].dt.date <= end)]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trading days", f"{len(view):,}")
        c2.metric("First close", f"{view['Close'].iloc[0]:,.2f}")
        c3.metric("Last close", f"{view['Close'].iloc[-1]:,.2f}")
        c4.metric("Change", f"{(view['Close'].iloc[-1] / view['Close'].iloc[0] - 1):+.1%}")
        show_chart(price_chart(view, overlays=(), bands=False, title=f"{ticker} - daily candles"))
        show_table(view.sort_values("Date", ascending=False), hide_index=True)

with tab_fresh:
    st.markdown("Download any Yahoo Finance symbol (e.g. `INFY.NS`, `MSFT`, `ETH-USD`) to preview it. "
                "For a project ticker you can then press **Use this data in the project**, so every later "
                "page works on your date range. To add a new ticker, edit `TICKERS` in notebook 00 and re-run the notebooks.")
    with st.form("fetch"):
        c1, c2, c3 = st.columns([2, 1, 1])
        symbol = c1.text_input("Symbol", key=keep("dl_symbol", ticker))
        start = c2.date_input("Start", key=keep("dl_start", dt.date(2022, 1, 1)))
        end = c3.date_input("End", key=keep("dl_end", dt.date.today()))
        submitted = st.form_submit_button("Fetch data", type="primary")
    if submitted:
        sym = symbol.strip().upper()
        try:
            with st.spinner(f"Downloading {sym}..."):
                raw = download_ticker(sym, str(start), str(end + dt.timedelta(days=1)))
                clean, removed = clean_ohlcv(raw)
            st.session_state["fetched"] = dict(symbol=sym, start=start, end=end, raw=raw, clean=clean, removed=removed)
        except Exception as err:
            st.session_state.pop("fetched", None)
            st.error(f"Download failed: {err}")

    # Kept in session state so the buttons below still have the data after the page reruns.
    fetched = st.session_state.get("fetched")
    if fetched:
        sym, clean = fetched["symbol"], fetched["clean"]
        st.success(f"{sym} · {fetched['start']} → {fetched['end']} · {len(clean):,} rows · "
                   f"removed {sum(fetched['removed'].values())} bad rows {fetched['removed']}")
        show_chart(price_chart(clean, overlays=(), bands=False, title=f"{sym} - daily candles"), key="fetched_chart")
        show_table(clean.tail(20), hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download CSV", clean.to_csv(index=False).encode(),
                           file_name=f"{sym}.csv", mime="text/csv")
        if sym in TICKERS:
            if c2.button("Use this data in the project", type="primary"):
                status = st.status(f"Rebuilding {sym} on {fetched['start']} → {fetched['end']}...", expanded=True)
                try:
                    use_fetched_data(sym, fetched["raw"], clean, fetched["start"], fetched["end"],
                                     progress=status.write)
                    status.update(label=f"{sym} now uses {fetched['start']} → {fetched['end']} on every page.",
                                  state="complete", expanded=False)
                    st.session_state["selected_ticker"] = sym
                except Exception as err:
                    status.update(label=f"Could not use this data: {err}", state="error")
        else:
            c2.caption(f"{sym} is not a project ticker ({', '.join(TICKERS)}), so it can only be previewed.")
