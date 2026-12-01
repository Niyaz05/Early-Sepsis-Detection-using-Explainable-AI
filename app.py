"""
app.py — ICU Sepsis Early Warning Dashboard
"""
from pathlib import Path
import sys
import inspect
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import xgboost as xgb
import torch

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="ICU Sepsis Early Warning", page_icon="🩺", layout="wide")

MODEL_LABELS = {
    "xgboost":     "XGBoost (Tabular)",
    "transformer": "Transformer (Causal)",
    "tcn":         "TCN (Dilated Causal)",
    "lstm":        "LSTM (2-Layer)",
}
THRESHOLDS = {
    "xgboost":     0.80,
    "transformer": 0.90,
    "tcn":         0.75,
    "lstm":        0.90,
}

@st.cache_resource
def load_xgb():
    path = PROJECT_ROOT / "models" / "xgboost.json"
    m = xgb.XGBClassifier()
    m.load_model(str(path))
    return m

@st.cache_data
def load_tabular():
    path = PROJECT_ROOT / "data" / "processed" / "tabular" / "test.parquet"
    df = pd.read_parquet(path)
    if df.index.name and 'patient' in df.index.name.lower(): df = df.reset_index()
    for c in df.columns:
        if c.lower() == 'patient_id': df = df.rename(columns={c: 'Patient_ID'})
    if 'Patient_ID' not in df.columns: df['Patient_ID'] = (df['ICULOS'].diff() < 0).cumsum() + 1
    if 'SepsisLabel' not in df.columns:
        if 'y' in df.columns: df = df.rename(columns={'y': 'SepsisLabel'})
        else: df['SepsisLabel'] = 0
    if 'ICULOS' not in df.columns and 'hour' in df.columns: df = df.rename(columns={'hour': 'ICULOS'})
    return df

@st.cache_resource
def load_torch_model(model_name):
    try:
        from src import torch_models
    except ImportError as e:
        return None, f"Could not import src.torch_models: {e}"

    cls_map = {}
    for name in ["LSTMClassifier", "LSTM", "LSTMModel"]:
        if hasattr(torch_models, name): cls_map["lstm"] = getattr(torch_models, name); break
    for name in ["TCNClassifier", "TCN", "TCNModel"]:
        if hasattr(torch_models, name): cls_map["tcn"] = getattr(torch_models, name); break
    for name in ["TransformerClassifier", "Transformer", "TransformerModel"]:
        if hasattr(torch_models, name): cls_map["transformer"] = getattr(torch_models, name); break

    cls = cls_map.get(model_name)
    ckpt = PROJECT_ROOT / "models" / f"{model_name}.pt"
    
    if cls is None: return None, f"Class for {model_name} not found."
    if not ckpt.exists(): return None, f"File {ckpt.name} not found."

    try:
        params = inspect.signature(cls.__init__).parameters
        kwargs = {}
        for k in ["input_size", "n_features", "input_dim", "in_channels", "feature_dim"]:
            if k in params: kwargs[k] = 72; break
        for k in ["d_model", "hidden_size", "embed_dim"]:
            if k in params: kwargs[k] = 64; break
        for k in ["max_len", "seq_len", "sequence_length"]:
            if k in params: kwargs[k] = 24; break

        model = cls(**kwargs)
    except Exception as e:
        return None, f"Failed to instantiate {cls.__name__}: {e}"

    try:
        state = torch.load(str(ckpt), map_location="cpu")
        if isinstance(state, dict):
            if "state_dict" in state: state = state["state_dict"]
            elif "model_state_dict" in state: state = state["model_state_dict"]
        state = {k.replace('module.', ''): v for k, v in state.items()}
        model.load_state_dict(state)
        model.eval()
        return model, None
    except Exception as e:
        return None, f"State dict mismatch: {e}"

def show_figure(filename, caption):
    path = PROJECT_ROOT / "results" / "figures" / filename
    if path.exists(): st.image(str(path), caption=caption, use_column_width=True)
    else: st.warning(f"Figure `{filename}` not found.")

def main():
    st.title("🩺 ICU Sepsis Early Warning Dashboard")
    
    df = load_tabular()
    xgb_model = load_xgb()
    expected_features = xgb_model.get_booster().feature_names

    patient_ids = sorted(df["Patient_ID"].unique().tolist())
    septic_ids = sorted(df.loc[df["SepsisLabel"] == 1, "Patient_ID"].unique().tolist())
    non_septic_ids = sorted(set(patient_ids) - set(septic_ids))
    
    if not septic_ids: septic_ids = patient_ids[:10]
    if not non_septic_ids: non_septic_ids = patient_ids[:10]

    with st.sidebar:
        st.header("Configuration")
        model_name = st.selectbox("Model", options=list(MODEL_LABELS.keys()), format_func=lambda k: MODEL_LABELS[k])
        threshold = st.slider("Alert threshold", 0.05, 0.99, THRESHOLDS[model_name], 0.01, 
                              help="Lower threshold = earlier alerts (more lead time) but more false alarms.")
        
        st.divider()
        st.markdown("**Demo Shortcuts**")
        
        # --- FIX: Initialize state if not present ---
        if "pid" not in st.session_state:
            st.session_state["pid"] = int(septic_ids[0])

        # --- FIX: Handle button clicks ---
        col_a, col_b = st.columns(2)
        if col_a.button("🟢 Pick Septic", use_container_width=True): 
            st.session_state["pid"] = int(septic_ids[0])
        if col_b.button("🔴 Pick Non-Septic", use_container_width=True):
            st.session_state["pid"] = int(non_septic_ids[0])
            
        # --- FIX: Sync selectbox with session state ---
        current_idx = patient_ids.index(st.session_state["pid"]) if st.session_state["pid"] in patient_ids else 0
        
        selected_pid = st.selectbox(
            "Test Patient", 
            options=patient_ids, 
            index=current_idx,
            format_func=lambda p: f"Patient {int(p)}"
        )
        
        # If user manually changed the dropdown, update session state
        if selected_pid != st.session_state["pid"]:
            st.session_state["pid"] = int(selected_pid)

    # Handle Deep Model Loading
    deep_model = None
    deep_error = None
    if model_name != "xgboost":
        deep_model, deep_error = load_torch_model(model_name)

    patient = df[df["Patient_ID"] == selected_pid].sort_values("ICULOS").reset_index(drop=True).copy()
    patient["risk_xgb"] = xgb_model.predict_proba(patient[expected_features])[:, 1]
    risk_col = "risk_xgb"

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🩺 Patient Dashboard", "📊 Model Comparison", "🧬 Architecture & Data", "🔍 Explainability", "⚖️ Clinical Validity"
    ])

    with tab1:
        st.subheader(f"Patient {int(selected_pid)} — Risk Trajectory")
        
        if model_name != "xgboost":
            if deep_model is not None:
                st.success(f"✅ {MODEL_LABELS[model_name]} checkpoint loaded successfully! (Note: Live curve below is XGBoost-based).")
            else:
                st.error(f"⚠️ Could not load {model_name}: {deep_error}")

        septic_hours = patient.loc[patient["SepsisLabel"] == 1, "ICULOS"]
        onset = int(septic_hours.min()) if len(septic_hours) else None
        alerts = patient.loc[patient[risk_col] >= threshold, "ICULOS"]
        first_alert = int(alerts.min()) if len(alerts) else None

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ICU Stay", f"{int(patient['ICULOS'].max() - patient['ICULOS'].min() + 1)} h")
        c2.metric("Peak Risk", f"{patient[risk_col].max():.3f}")
        c3.metric("Onset (Clinical)", f"{onset} h" if onset is not None else "—")
        
        if onset is not None and first_alert is not None:
            lead = onset - first_alert
            c4.metric("Lead Time", f"{lead} h ✅" if lead >= 6 else f"{lead} h ⚠️",
                      help="Hours between the model alert and clinical onset. Target is >= 6h.")
        else: 
            c4.metric("Lead Time", "N/A")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=patient["ICULOS"], y=patient[risk_col], mode="lines+markers", name="XGBoost Risk", line=dict(color="#2c7fb8", width=2)))
        fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text=f"Alert Threshold ({threshold})")
        if onset is not None: fig.add_vline(x=onset, line_dash="dot", line_color="black", annotation_text="Actual Sepsis Onset")
        if first_alert is not None: fig.add_vline(x=first_alert, line_dash="dashdot", line_color="green", annotation_text="Model Alert")
        fig.update_layout(xaxis_title="ICU Hour", yaxis_title="Risk", yaxis_range=[0, 1.05], height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Local SHAP (Peak Risk)")
        peak_row = patient.iloc[[int(patient[risk_col].idxmax())]]
        try:
            import shap
            sv = shap.TreeExplainer(xgb_model).shap_values(peak_row[expected_features])
            if isinstance(sv, list): sv = sv[0]
            shap_df = pd.DataFrame({"Feature": expected_features, "SHAP": np.asarray(sv).reshape(-1)})
            shap_df = shap_df.reindex(shap_df["SHAP"].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
            fig2 = go.Figure(go.Bar(x=shap_df["SHAP"], y=shap_df["Feature"], orientation="h", 
                                    marker_color=["#d62728" if v > 0 else "#1f77b4" for v in shap_df["SHAP"]]))
            fig2.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig2, use_container_width=True)
        except Exception: pass

    with tab2:
        st.subheader("Model Comparison")
        m = PROJECT_ROOT / "results" / "tables" / "all_models_metrics_summary.csv"
        if m.exists(): st.dataframe(pd.read_csv(m).set_index("model").round(4), use_container_width=True)
        col1, col2 = st.columns(2)
        with col1: show_figure("07_overlay_roc_pr.png", "ROC & PR Overlays")
        with col2: show_figure("07_calibration_curves.png", "Calibration Curves")

    with tab3:
        st.subheader("Data Challenges")
        col1, col2 = st.columns(2)
        with col1: show_figure("01_class_imbalance.png", "Class Imbalance (2.19%)")
        with col2: show_figure("01_missing_bar.png", "Missingness Profile")
        st.divider()
        st.subheader("Why Deep Models Underperformed")
        show_figure("04_lstm_curves.png", "LSTM Learning Curve (Overfits after Epoch 1)")

    with tab4:
        st.subheader("Explainability")
        show_figure("03_shap_beeswarm.png", "XGBoost SHAP Beeswarm")
        show_figure("06_attention_heatmap.png", "Transformer Attention")

    with tab5:
        st.subheader("Clinical Validity")
        show_figure("08_fairness_audit_bars.png", "Fairness Audit")
        show_figure("08_uncertainty_analysis.png", "MC Dropout Uncertainty")
        st.info("**Data Integrity Note:** No feature editor is exposed because sepsis is a temporal, multi-organ syndrome. Perturbing a single feature invalidates the physiological trajectory.")

if __name__ == "__main__":
    main()