"""Streamlit demo: score one transaction with the two final models and explain the score with SHAP.

    streamlit run app/app.py
Needs models/final_single.joblib and models/final_ensemble.joblib (python scripts/final_evaluate.py).
After scripts/run_final_hardneg.py, models/final_*_hardneg.joblib are offered as extra choices as well.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from iafd.config import load_config, resolve
from iafd.data import TYPES
from iafd.serving import (OPS, OP_LABEL, auto_balances, default_background, decide, explain_row, format_probability,
                          load_bundles, make_row, score_row, verdict)

st.set_page_config(page_title="Explainable fraud detection", layout="wide")
st.title("Explainable AI-Based Fraud Detection Using Ensemble Learning and SHAP")
st.caption("Two final models trained on PaySim with a chronological split. PaySim is synthetic: the scores show how the "
           "method behaves on this data, not how real bank fraud would look.")

cfg = load_config()


@st.cache_resource
def get_bundles():
    return load_bundles(resolve(cfg["paths"]["models_dir"]))


def _background_version() -> str:
    """Version string for the SHAP background data: the dev parquet's mtime/size when it exists.

    The background is cached by (model, version), so creating or replacing the dev sample after the
    app started actually changes the background instead of silently reusing a stale synthetic one.
    """
    p = resolve(cfg["paths"]["dev_parquet"])
    if p.exists():
        st_ = p.stat()
        return f"dev:{st_.st_mtime_ns}:{st_.st_size}"
    return "synthetic"


@st.cache_resource
def get_background(key: str, bg_version: str):
    return default_background(get_bundles()[key], 100, resolve(cfg["paths"]["dev_parquet"]))


try:
    bundles = get_bundles()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# (type, amount, sender before, sender after, receiver before, receiver after, auto-fill the 'after' balances)
PRESETS = {
    "Full-balance TRANSFER (fraud-like)": ("TRANSFER", 250000.0, 250000.0, 0.0, 0.0, 0.0, False),
    "Ordinary CASH_OUT": ("CASH_OUT", 5000.0, 80000.0, 75000.0, 20000.0, 25000.0, True),
    "Small PAYMENT": ("PAYMENT", 64.0, 900.0, 836.0, 0.0, 0.0, True),
}
FIELDS = ("type", "amount", "old_o", "new_o", "old_d", "new_d", "auto")
for k, v in zip(FIELDS, PRESETS["Full-balance TRANSFER (fraud-like)"]):
    st.session_state.setdefault(k, v)


def recalc():
    """Fill the 'after' balances from the amount when automatic mode is on."""
    if st.session_state["auto"]:
        st.session_state["new_o"], st.session_state["new_d"] = auto_balances(
            st.session_state["type"], st.session_state["amount"], st.session_state["old_o"], st.session_state["old_d"])


def load_preset(name):
    for k, v in zip(FIELDS, PRESETS[name]):
        st.session_state[k] = v
    # Keep the auto-filled 'after' balances consistent with the preset: without this, loading a
    # preset while auto-fill is on leaves the old 'after' balances on screen until a field changes.
    recalc()


MODEL_LABELS = {"single": "Single model (best under high imbalance)", "ensemble": "Ensemble",
                "single_hardneg": "Single model + hard-negative training",
                "ensemble_hardneg": "Ensemble + hard-negative training"}

with st.sidebar:
    st.header("Model")
    model_options = [k for k in ("single", "ensemble", "single_hardneg", "ensemble_hardneg") if k in bundles]
    which = st.radio("Final model", model_options, format_func=lambda k: MODEL_LABELS[k])
    op = st.selectbox("Operating point", OPS, format_func=lambda o: OP_LABEL[o])
    st.header("Examples")
    for name in PRESETS:
        st.button(name, on_click=load_preset, args=(name,))
    b = bundles[which]
    desc = (f"{b['model']} ({b['strategy']} class weight)" if which.startswith("single")
            else " + ".join(f"{m['model']}({m['strategy']})" for m in b["members"]) + f", {b['aggregator']}")
    hn = b.get("hardneg_weight")
    st.caption(f"Using: {desc}. Features: {b['feature_set']}. Type gating: "
               f"{'on, scored types ' + ', '.join(b['allowed_types']) if b.get('gate') else 'off'}."
               f"{' Hard-negative weight: ' + format(hn, 'g') + '.' if hn and hn > 1 else ''}")
    if st.button("Reload models",
                 help="Models are cached when the app starts. Use this after retraining so the new "
                      "models are loaded without restarting the server."):
        get_bundles.clear()
        get_background.clear()
        st.rerun()

st.checkbox("Fill the 'after' balances automatically (a normal transaction)", key="auto", on_change=recalc,
            help="Sender pays the amount (CASH_IN adds it); the receiver gains it for TRANSFER and CASH_OUT. "
                 "Turn it off to enter balances that do not add up, which is what many frauds in PaySim look like "
                 "(for example the receiver balance staying unchanged).")
auto = st.session_state["auto"]
c1, c2, c3 = st.columns(3)
tx_type = c1.selectbox("Transaction type", list(TYPES), key="type", on_change=recalc)
amount = c1.number_input("Amount", min_value=0.0, step=100.0, key="amount", on_change=recalc)
old_o = c2.number_input("Sender balance before", min_value=0.0, step=100.0, key="old_o", on_change=recalc)
new_o = c2.number_input("Sender balance after", min_value=0.0, step=100.0, key="new_o", disabled=auto)
old_d = c3.number_input("Receiver balance before", min_value=0.0, step=100.0, key="old_d", on_change=recalc)
new_d = c3.number_input("Receiver balance after", min_value=0.0, step=100.0, key="new_d", disabled=auto)

if st.button("Score this transaction", type="primary"):
    row = make_row(tx_type, amount, old_o, new_o, old_d, new_d)
    res = score_row(b, row)
    flagged, thr = decide(b, res["score"], op)
    v = verdict(res["score"], thr, flagged, res["gated"])
    (st.error if flagged else st.success)(v["headline"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Fraud score", format_probability(res["score"]))
    m2.metric("Flag threshold", "never flags" if not np.isfinite(thr) else format_probability(thr))
    m3.metric("Score vs threshold", v["ratio_text"])
    st.caption(v["explanation"] + " A transaction is flagged when its score is above the threshold; the threshold was "
               "chosen on validation data for the selected operating point.")
    if res["gated"]:
        st.info(f"Type {tx_type} had no fraud in the training data, so it is scored 0 and never flagged. "
                f"This is a property of PaySim, not a guarantee for other data.")
    else:
        # A SHAP failure (for example a changed background file or a shap/sklearn version
        # mismatch) used to raise an unhandled traceback and kill the page, even though the
        # score above was already computed. Show the score and a plain error instead.
        sv = None
        with st.spinner("Computing SHAP explanation..."):
            try:
                sv, base, scale = explain_row(b, row, get_background(which, _background_version()))
            except Exception as e:  # noqa: BLE001 - the app must stay usable when explaining fails
                st.error(f"Could not compute the SHAP explanation ({e}). The score above is unaffected; "
                         "check that the models match the installed shap / scikit-learn versions and retry.")
        if sv is not None:
            top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(10)[::-1]
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(top.index, top.values, color=["#d62728" if v > 0 else "#1f77b4" for v in top.values])
            ax.axvline(0, color="grey", lw=0.8)
            ax.set_xlabel(f"SHAP value ({scale}); red raises the fraud score, blue lowers it")
            ax.set_title(f"Why this score? (starting point {base:.3f} for a typical transaction)")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)  # free the figure: without this, every scored transaction leaks one
            st.caption("SHAP shows how each feature moved this score away from a typical transaction. "
                       "It explains the model, not whether the transaction is truly fraud.")
