"""
Streamlit dashboard for Aircraft Engine Predictive Maintenance.
Run: streamlit run dashboard/app.py
"""

import json
import pickle
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="Aircraft Engine Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("✈️ Aircraft Engine Predictive Maintenance")
st.caption("Turbofan Engine RUL (Remaining Useful Life) Prediction · NASA C-MAPSS Dataset")

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_predictions():
    return pd.read_csv(DATA_DIR / "test_predictions.csv")

@st.cache_data
def load_train():
    return pd.read_csv(DATA_DIR / "train_processed.csv")

@st.cache_data
def load_metrics():
    with open(MODEL_DIR / "metrics.json") as f:
        return json.load(f)

try:
    preds = load_predictions()
    train = load_train()
    metrics = load_metrics()
except FileNotFoundError:
    st.error("Run `python src/generate_data.py` and `python src/train.py` first.")
    st.stop()

# ── KPI row ────────────────────────────────────────────────────────────────────
best_model = min(metrics, key=lambda k: metrics[k]["MAE"])
best = metrics[best_model]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Best Model", best_model)
col2.metric("MAE (cycles)", f"{best['MAE']:.1f}")
col3.metric("RMSE (cycles)", f"{best['RMSE']:.1f}")
col4.metric("R² Score", f"{best['R2']:.3f}")

st.divider()

# ── Model comparison ──────────────────────────────────────────────────────────
st.subheader("Model Comparison")
metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})

col_a, col_b = st.columns(2)
with col_a:
    fig = px.bar(metrics_df, x="Model", y="MAE", color="Model",
                 title="Mean Absolute Error (lower is better)",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    fig = px.bar(metrics_df, x="Model", y="R2", color="Model",
                 title="R² Score (higher is better)",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)

# ── Predicted vs Actual ────────────────────────────────────────────────────────
st.subheader("Predicted vs Actual RUL")
fig = go.Figure()
fig.add_trace(go.Scatter(x=preds["RUL_true"], y=preds["RUL_pred"],
                          mode="markers", marker=dict(color="steelblue", opacity=0.6, size=6),
                          name="Engines"))
max_val = max(preds["RUL_true"].max(), preds["RUL_pred"].max())
fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val],
                          mode="lines", line=dict(color="red", dash="dash"),
                          name="Perfect prediction"))
fig.update_layout(xaxis_title="Actual RUL (cycles)", yaxis_title="Predicted RUL (cycles)",
                  height=420)
st.plotly_chart(fig, use_container_width=True)

# ── Engine degradation explorer ────────────────────────────────────────────────
st.subheader("Engine Degradation Explorer")
unit_ids = sorted(train["unit"].unique())
selected_unit = st.selectbox("Select engine unit:", unit_ids, index=0)

unit_data = train[train["unit"] == selected_unit]
sensor_cols = [c for c in unit_data.columns if c not in {"unit", "cycle", "RUL"}]
selected_sensor = st.selectbox("Select sensor:", sensor_cols)

col_x, col_y = st.columns(2)
with col_x:
    fig = px.line(unit_data, x="cycle", y=selected_sensor,
                  title=f"Engine {selected_unit} — {selected_sensor}",
                  color_discrete_sequence=["#2196F3"])
    st.plotly_chart(fig, use_container_width=True)

with col_y:
    fig = px.line(unit_data, x="cycle", y="RUL",
                  title=f"Engine {selected_unit} — Remaining Useful Life",
                  color_discrete_sequence=["#F44336"])
    fig.add_hline(y=30, line_dash="dot", line_color="orange",
                  annotation_text="⚠ Critical threshold (30 cycles)")
    st.plotly_chart(fig, use_container_width=True)

# ── Risk fleet overview ────────────────────────────────────────────────────────
st.subheader("Fleet Risk Overview")

def risk_label(rul):
    if rul <= 30:
        return "🔴 Critical"
    elif rul <= 75:
        return "🟡 Warning"
    else:
        return "🟢 Healthy"

preds["Risk"] = preds["RUL_pred"].apply(risk_label)
risk_counts = preds["Risk"].value_counts().reset_index()
risk_counts.columns = ["Risk Level", "Count"]

col_p, col_t = st.columns([1, 2])
with col_p:
    fig = px.pie(risk_counts, names="Risk Level", values="Count",
                 color="Risk Level",
                 color_discrete_map={"🔴 Critical": "#ef5350",
                                      "🟡 Warning": "#FFA726",
                                      "🟢 Healthy": "#66BB6A"})
    st.plotly_chart(fig, use_container_width=True)

with col_t:
    st.dataframe(
        preds[["unit", "RUL_true", "RUL_pred", "Risk"]]
        .rename(columns={"unit": "Engine", "RUL_true": "Actual RUL",
                         "RUL_pred": "Predicted RUL", "Risk": "Status"})
        .sort_values("Predicted RUL")
        .reset_index(drop=True),
        use_container_width=True,
        height=320,
    )
