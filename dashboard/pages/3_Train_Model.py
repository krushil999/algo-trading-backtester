import joblib
import streamlit as st

from common import MODEL_REPORTS_DIR, features_path, keep, load_csv, model_path, page_setup, require, show_chart, show_table
from core.charts import model_comparison_chart
from core.config import TRAIN_RATIO
from core.models import build_models, train_ticker

ticker = page_setup("3 · Train Model", "Phase 7 · Logistic Regression, Random Forest and XGBoost")

if not require(features_path(ticker), "03_feature_engineering.ipynb"):
    st.stop()

st.subheader("Saved model (from notebook 05)")
metrics_file = MODEL_REPORTS_DIR / f"{ticker}_metrics.csv"
if require(model_path(ticker), "05_model_training.ipynb") and metrics_file.exists():
    bundle = joblib.load(model_path(ticker))
    m = bundle["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", bundle["model_name"])
    c2.metric("Test accuracy", f"{m['test_accuracy']:.1%}", f"{m['test_accuracy'] - m['baseline']:+.1%} vs baseline")
    c3.metric("ROC AUC", f"{m['roc_auc']:.3f}")
    c4.metric("Test period", f"{bundle['test_start']:%d %b %Y} →")
    saved = load_csv(metrics_file, dates=False)
    show_chart(model_comparison_chart(saved, f"{ticker} - model comparison"))
    show_table(saved.set_index("model").round(3))
    st.caption("Chosen by cross-validation accuracy inside the training period. The test period is only "
               "used for the final score, so it is an honest estimate.")

st.subheader("Retrain with different settings")
st.caption("This is for experimenting only. The result is shown here but **not saved**, so the backtests still use "
           "the saved model. To change the saved model, edit notebook 05 and re-run it.")
with st.form("train"):
    c1, c2 = st.columns([2, 1])
    choices = c1.multiselect("Models", list(build_models().keys()), key=keep("tm_models", list(build_models().keys())))
    ratio = c2.slider("Training share", 0.6, 0.9, step=0.05, key=keep("tm_ratio", float(TRAIN_RATIO)))
    go = st.form_submit_button("Train", type="primary")
if go:
    if not choices:
        st.error("Pick at least one model.")
    else:
        with st.spinner("Training with 5-fold time-series cross-validation..."):
            metrics, bundle = train_ticker(ticker, model_names=choices, train_ratio=ratio, save=False)
        st.success(f"Best by CV accuracy: **{bundle['model_name']}** · test period from {bundle['test_start']:%d %b %Y}")
        show_chart(model_comparison_chart(metrics, f"{ticker} - retrained ({ratio:.0%} train)"))
        show_table(metrics.set_index("model").round(3))
