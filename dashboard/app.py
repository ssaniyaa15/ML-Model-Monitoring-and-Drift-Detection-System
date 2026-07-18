import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# Add project root to path so we can import src modules
import sys
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src import config
from src.report_generator import generate_batch_report
from src.alert_engine import get_alert_history

# Set page config
st.set_page_config(
    page_title="ML Model Monitoring & Drift Detection",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
    .main {
        background-color: #0f1116;
        color: #ffffff;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1b1e24;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
        color: #8a90a0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2b303c;
        color: #00ffcc !important;
        border-bottom: 2px solid #00ffcc;
    }
    .metric-card {
        background-color: #161a22;
        border: 1px solid #2b303c;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("📊 ML Model Monitoring & Drift Detection System")
st.markdown("---")

# Verify model and data exist
if not config.MODEL_PATH.exists() or not config.REFERENCE_DATA_PATH.exists():
    st.error("⚠️ Baseline artifacts or reference data are missing! Please run the preparation and training scripts first:")
    st.code("python -m scripts.prepare_data\npython -m src.baseline_model")
    st.stop()

# Load reference data and baseline metrics
@st.cache_data
def load_reference_df():
    return pd.read_csv(config.REFERENCE_DATA_PATH)

reference_df = load_reference_df()

with open(config.BASELINE_METRICS_PATH, "r") as f:
    baseline_metrics = json.load(f)

# Sidebar Configuration
st.sidebar.header("📁 Control Panel")

# Get list of current batches
if config.CURRENT_BATCHES_DIR.exists():
    batch_files = sorted(list(config.CURRENT_BATCHES_DIR.glob("*.csv")))
    batch_names = [f.stem for f in batch_files]
else:
    batch_names = []

if not batch_names:
    st.sidebar.warning("No evaluation batches found in data/current_batches/")
    selected_batch_name = None
else:
    selected_batch_name = st.sidebar.selectbox("Select Current Batch", batch_names)

run_check = st.sidebar.button("🚀 Run Drift Check")

st.sidebar.markdown("### ⚙️ Threshold Config")
st.sidebar.write(f"**PSI Threshold:** {config.PSI_THRESHOLD}")
st.sidebar.write(f"**KS p-value Threshold:** {config.KS_PVALUE_THRESHOLD}")
st.sidebar.write(f"**Domain AUC Threshold:** {config.DOMAIN_AUC_THRESHOLD}")
st.sidebar.write(f"**F1 Degradation Threshold:** {config.PERFORMANCE_F1_DROP_THRESHOLD * 100:.1f}%")

# Reset History button
if st.sidebar.button("🗑️ Reset Run History"):
    if config.ALERT_LOG_PATH.exists():
        config.ALERT_LOG_PATH.unlink()
        st.sidebar.success("Log history cleared!")
    else:
        st.sidebar.info("History is already empty.")

# Main dashboard logic
if selected_batch_name:
    batch_file_path = config.CURRENT_BATCHES_DIR / f"{selected_batch_name}.csv"
    batch_df = pd.read_csv(batch_file_path)
    
    # Store report in session state to persist between user interactions
    if "current_report" not in st.session_state or st.session_state.get("batch_id") != selected_batch_name or run_check:
        with st.spinner("Executing detection pipelines..."):
            report = generate_batch_report(selected_batch_name, batch_df, reference_df)
            st.session_state["current_report"] = report
            st.session_state["batch_id"] = selected_batch_name
            if run_check:
                st.success(f"Drift check completed for {selected_batch_name}!")
    
    report = st.session_state["current_report"]
    
    # Metrics Summaries (KPIs)
    col1, col2, col3, col4 = st.columns(4)
    
    retrain_verdict = report["alert"]["retrain_recommended"]
    domain_auc = report["multivariate"]["domain_classifier_auc"]
    flagged_uni_count = sum(1 for f in report["univariate"] if f["drift_flag"])
    
    with col1:
        if retrain_verdict:
            st.markdown(
                '<div class="metric-card" style="border-left: 5px solid #ff4b4b;">'
                '<p style="color:#8a90a0; margin:0;">VERDICT</p>'
                '<h2 style="color:#ff4b4b; margin:0;">RETRAIN</h2>'
                '<span style="font-size:12px;color:#8a90a0;">Action Recommended</span>'
                '</div>', 
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="metric-card" style="border-left: 5px solid #00cc66;">'
                '<p style="color:#8a90a0; margin:0;">VERDICT</p>'
                '<h2 style="color:#00cc66; margin:0;">STABLE</h2>'
                '<span style="font-size:12px;color:#8a90a0;">Model Healthy</span>'
                '</div>', 
                unsafe_allow_html=True
            )
            
    with col2:
        auc_color = "#ff4b4b" if domain_auc > config.DOMAIN_AUC_THRESHOLD else "#00ffcc"
        st.markdown(
            f'<div class="metric-card" style="border-left: 5px solid {auc_color};">'
            f'<p style="color:#8a90a0; margin:0;">DOMAIN AUC</p>'
            f'<h2 style="color:{auc_color}; margin:0;">{domain_auc:.3f}</h2>'
            f'<span style="font-size:12px;color:#8a90a0;">Dataset-level shift</span>'
            f'</div>',
            unsafe_allow_html=True
        )
        
    with col3:
        uni_color = "#ff4b4b" if flagged_uni_count > 0 else "#00cc66"
        st.markdown(
            f'<div class="metric-card" style="border-left: 5px solid {uni_color};">'
            f'<p style="color:#8a90a0; margin:0;">UNIVARIATE DRIFTS</p>'
            f'<h2 style="color:{uni_color}; margin:0;">{flagged_uni_count} / {len(config.MONITORED_FEATURES)}</h2>'
            f'<span style="font-size:12px;color:#8a90a0;">Flagged features</span>'
            f'</div>',
            unsafe_allow_html=True
        )
        
    with col4:
        perf_avail = report["performance"]["labels_available"]
        if perf_avail:
            f1_score_val = report["performance"]["metrics"]["f1"]
            f1_color = "#ff4b4b" if report["performance"]["performance_degradation"] else "#00ffcc"
            st.markdown(
                f'<div class="metric-card" style="border-left: 5px solid {f1_color};">'
                f'<p style="color:#8a90a0; margin:0;">BATCH F1 SCORE</p>'
                f'<h2 style="color:{f1_color}; margin:0;">{f1_score_val:.4f}</h2>'
                f'<span style="font-size:12px;color:#8a90a0;">Baseline: {baseline_metrics["f1"]:.4f}</span>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="metric-card" style="border-left: 5px solid #ffcc00;">'
                '<p style="color:#8a90a0; margin:0;">BATCH F1 SCORE</p>'
                '<h2 style="color:#ffcc00; margin:0;">PROXY</h2>'
                '<span style="font-size:12px;color:#8a90a0;">Labels Missing</span>'
                '</div>',
                unsafe_allow_html=True
            )
            
    st.markdown("### 🔔 Alert Reasoning")
    for reason in report["alert"]["reasons"]:
        if "stable" in reason.lower():
            st.success(reason)
        else:
            st.error(reason)

    # Tabs
    tab1, tab2, tab3 = st.tabs([
        "📊 Univariate Feature Drift", 
        "🧠 Multivariate (Domain Classifier)", 
        "📈 Performance Tracking"
    ])
    
    with tab1:
        st.subheader("Feature-by-Feature Statistical Drift (PSI & KS)")
        st.write("Univariate statistical checks compare reference data and current batch values independently for each feature.")
        
        # Convert results to DataFrame
        uni_df = pd.DataFrame(report["univariate"])
        
        # Style table
        def highlight_drift(row):
            return ['background-color: rgba(255, 75, 75, 0.25); border: 1px solid #ff4b4b;' if row.drift_flag else '' for _ in row]
            
        styled_df = uni_df.style.apply(highlight_drift, axis=1).format({
            "ks_stat": "{:.4f}",
            "ks_pvalue": "{:.4e}",
            "psi_score": "{:.4f}"
        })
        
        st.dataframe(styled_df, use_container_width=True)
        
        st.info("💡 **Why both KS and PSI?** KS test measures whether distribution shapes match, but is hypersensitive on large datasets. PSI measures standard shifts and magnitudes. In this system, BOTH must fail to trigger a feature drift flag, which eliminates false positive alarms due to sample size noise.")
        
    with tab2:
        st.subheader("Multivariate Shift Analysis (Domain Classifier)")
        st.write("A Random Forest classifier is trained to distinguish reference data (0) from current batch data (1). "
                 "If AUC is high (>0.75), they are statistically distinct, indicating joint/multivariate distribution drift.")
        
        col_auc, col_imp = st.columns([1, 2])
        
        with col_auc:
            st.write("")
            st.metric("Domain Classifier AUC-ROC", f"{domain_auc:.4f}")
            if domain_auc > config.DOMAIN_AUC_THRESHOLD:
                st.error("⚠️ **High Distinguishability!** Reference and current batches are highly distinct. This signifies multivariate drift (correlations or multiple features have shifted).")
            else:
                st.success("✅ **Low Distinguishability.** Reference and current datasets look similar. No multivariate drift detected.")
                
        with col_imp:
            st.markdown("#### Top Drivers of Drift (Feature Importance)")
            importances = report["multivariate"]["feature_importances"]
            
            # Plot
            fig, ax = plt.subplots(figsize=(6, 3))
            fig.patch.set_facecolor('#0f1116')
            ax.set_facecolor('#161a22')
            
            top_feats = list(importances.keys())[:5]
            top_vals = [importances[f] for f in top_feats]
            
            y_pos = np.arange(len(top_feats))
            ax.barh(y_pos, top_vals, align='center', color='#00ffcc')
            ax.set_yticks(y_pos)
            ax.set_yticklabels(top_feats, color='white')
            ax.invert_yaxis()  # top-down
            ax.set_xlabel('Importance Score', color='white')
            ax.tick_params(colors='white')
            ax.spines['bottom'].set_color('#2b303c')
            ax.spines['top'].set_color('none')
            ax.spines['left'].set_color('#2b303c')
            ax.spines['right'].set_color('none')
            
            plt.tight_layout()
            st.pyplot(fig)
            
    with tab3:
        st.subheader("Model Performance & Proxy Drift")
        perf_res = report["performance"]
        
        if perf_res["labels_available"]:
            st.success("Target labels (ground truth) were found in this batch. Standard performance metrics are available:")
            
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric("Accuracy", f"{perf_res['metrics']['accuracy']:.2%}", 
                          f"{perf_res['metrics']['accuracy'] - baseline_metrics['accuracy']:.2%} vs baseline")
            with m_col2:
                st.metric("Precision", f"{perf_res['metrics']['precision']:.2%}",
                          f"{perf_res['metrics']['precision'] - baseline_metrics['precision']:.2%} vs baseline")
            with m_col3:
                st.metric("Recall", f"{perf_res['metrics']['recall']:.2%}",
                          f"{perf_res['metrics']['recall'] - baseline_metrics['recall']:.2%} vs baseline")
            with m_col4:
                st.metric("F1 Score", f"{perf_res['metrics']['f1']:.4f}",
                          f"{perf_res['metrics']['f1'] - baseline_metrics['f1']:.4f} vs baseline")
                
            if perf_res["performance_degradation"]:
                st.error(f"⚠️ **Performance Degradation Detected!** F1 score has dropped by more than {config.PERFORMANCE_F1_DROP_THRESHOLD*100:.1f}% from the baseline F1 of {baseline_metrics['f1']:.4f}.")
            else:
                st.success("F1 score is stable compared to reference baseline.")
                
        else:
            st.warning("⚠️ **Ground truth labels are missing in this batch.** Running prediction probability distribution proxy checks...")
            
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.write("**Average Predicted Delinquency Probability:**")
                st.write(f"- Baseline expected: `{perf_res['metrics']['prediction_mean_ref']:.4f}`")
                st.write(f"- Batch observed: `{perf_res['metrics']['prediction_mean_curr']:.4f}`")
                
                diff = perf_res['metrics']['prediction_mean_curr'] - perf_res['metrics']['prediction_mean_ref']
                st.write(f"- Difference: `{diff:+.4f}`")
                
            with col_p2:
                st.write("**Prediction Distribution Shift test (KS Test on output probabilities):**")
                st.write(f"- KS Statistic: `{perf_res['metrics']['prediction_shift_ks_stat']:.4f}`")
                st.write(f"- p-value: `{perf_res['metrics']['prediction_shift_pvalue']:.4e}`")
                
            if perf_res["proxy_drift_detected"]:
                st.error("⚠️ **Warning: Prediction output probabilities have shifted significantly.** The model is outputting risk ratings that diverge from training distribution. Highly recommend collecting labels or verifying incoming pipeline.")
            else:
                st.success("Prediction distribution appears stable relative to training-time outputs.")

# History section
st.markdown("---")
st.header("📈 Historical Trends & Alert Logs")

history = get_alert_history()

if not history:
    st.info("No runs logged yet. Select a batch and click 'Run Drift Check' to write logs.")
else:
    hist_df = pd.DataFrame(history)
    
    # 1. Performance over time plot
    st.subheader("Performance Metric (F1 Score) Trend")
    # Filter only rows that have labels available and non-empty f1_score
    labeled_runs = hist_df[hist_df["labels_available"] == True].copy()
    
    if labeled_runs.empty:
        st.info("No runs with labels available have been checked yet. Performance line chart requires ground-truth labels.")
    else:
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#0f1116')
        ax.set_facecolor('#161a22')
        
        # Plot batch values
        ax.plot(labeled_runs["batch_id"], labeled_runs["f1_score"], marker='o', color='#00ffcc', label="Observed Batch F1")
        # Plot baseline reference line
        ax.axhline(y=baseline_metrics["f1"], color='#ff4b4b', linestyle='--', label=f"Baseline F1 ({baseline_metrics['f1']:.4f})")
        
        ax.set_ylabel("F1 Score", color='white')
        ax.set_xlabel("Checked Batches", color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#161a22', edgecolor='#2b303c', labelcolor='white')
        ax.grid(color='#2b303c', linestyle=':', alpha=0.5)
        ax.spines['bottom'].set_color('#2b303c')
        ax.spines['top'].set_color('none')
        ax.spines['left'].set_color('#2b303c')
        ax.spines['right'].set_color('none')
        
        plt.tight_layout()
        st.pyplot(fig)
        
    # 2. History table
    st.subheader("Alert Log history")
    
    # Clean up column order and names for display
    display_cols = [
        "timestamp", "batch_id", "domain_auc", "univariate_flags_count",
        "labels_available", "f1_score", "retrain_recommended", "reasons"
    ]
    st.dataframe(hist_df[display_cols], use_container_width=True)
