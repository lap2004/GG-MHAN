"""
GG-MHAN Windows Desktop Application (Streamlit).
Local web interface for real-time drug-drug interaction prediction on Windows.
Runs 100% offline using the trained PyTorch GG-MHAN model checkpoint.
"""

import os
import json
import time
import datetime
import pandas as pd
import streamlit as st

from inference_engine import DesktopInferenceEngine
from visualizer import plot_interaction_network, plot_interaction_matrix

# Page configuration
st.set_page_config(
    page_title="GG-MHAN Drug Interaction Research",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean scientific styling
st.markdown("""
<style>
    .main-title {
        font-size: 26px;
        font-weight: 700;
        color: #00668B;
        margin-bottom: 2px;
    }
    .sub-title {
        font-size: 14px;
        color: #555555;
        margin-bottom: 16px;
    }
    .disclaimer-box {
        background-color: #FFF3CD;
        border-left: 5px solid #FFA000;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 13px;
        color: #856404;
        margin-bottom: 16px;
    }
    .metric-card {
        background-color: #F8F9FA;
        border: 1px solid #E9ECEF;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    return DesktopInferenceEngine()


def main():
    engine = load_engine()
    supported_drugs = engine.get_supported_drugs()

    # Sidebar: Model Specs & Presets
    with st.sidebar:
        st.image("https://img.shields.io/badge/Model-GG--MHAN%20v3%20Real-blue.svg", use_column_width=False)
        st.markdown("### 🧬 Architecture Overview")
        st.markdown("""
        - **Model**: GG-MHAN v3 (Multi-Hop Graph-Guided Attention)
        - **Dataset**: Stanford BioSNAP ChCh-Miner (37,652 Authentic Pairs)
        - **Input**: 1024-bit RDKit Morgan Fingerprints (ECFP4)
        - **Relational Bias**: 4-Channel Shortest-Path Geodesic Tensor $B(R)$
        - **Attention**: 4 Heads, $d=128$, Multi-Hop $G_{train}$ Convolution
        - **Execution Engine**: Local PyTorch CPU (Sub-5ms Latency)
        - **Data Privacy**: 100% Offline (No Cloud Egress)
        """)

        st.divider()

        st.markdown("### ⚡ Quick Presets")
        preset = st.selectbox(
            "Select a preconfigured clinical regimen:",
            [
                "Custom Selection",
                "Cardiology & Anticoagulation: Warfarin + Aspirin + Simvastatin",
                "Neuropsychiatric & Epilepsy: Phenytoin + Clozapine + Paroxetine",
                "Antiviral & Metabolism: Ritonavir + Warfarin + Phenytoin"
            ]
        )

        st.divider()
        st.markdown("### ⚠️ Research Disclaimer")
        st.caption(
            "This software is an academic research prototype. Predictions are computed "
            "experimentally by the GG-MHAN deep neural network and must NOT be used as "
            "clinical advice or diagnostic truth. The absence of a predicted interaction does "
            "not constitute proof of safety."
        )

    # Main Area: Title
    st.markdown('<div class="main-title">💊 GG-MHAN: Multi-Drug Interaction Research Platform</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Graph-Guided Multi-Head Attention for Multi-Drug Regimen Interaction Prediction (Windows Desktop Local UI)</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="disclaimer-box">
        <strong>⚠️ Scientific Research Prototype:</strong> Designed for pharmacoinformatics research and validation.
        All inference runs locally on your PC. No patient or prescription data is transmitted over the internet.
    </div>
    """, unsafe_allow_html=True)

    # Preset drug mapper
    name_to_drug = {d["name"]: d for d in supported_drugs}
    preset_selections = []
    if preset == "Cardiology & Anticoagulation: Warfarin + Aspirin + Simvastatin":
        preset_selections = [d["name"] for d in supported_drugs if d["name"] in ["Warfarin", "Aspirin", "Simvastatin"]]
    elif preset == "Neuropsychiatric & Epilepsy: Phenytoin + Clozapine + Paroxetine":
        preset_selections = [d["name"] for d in supported_drugs if d["name"] in ["Phenytoin", "Clozapine", "Paroxetine"]]
    elif preset == "Antiviral & Metabolism: Ritonavir + Warfarin + Phenytoin":
        preset_selections = [d["name"] for d in supported_drugs if d["name"] in ["Ritonavir", "Warfarin", "Phenytoin"]]

    # Drug Selection Interface
    st.subheader("1. Drug Selection & Regimen Formulation")
    drug_options = [d["name"] for d in supported_drugs]

    selected_names = st.multiselect(
        "Search and select medications (at least 2 required):",
        options=drug_options,
        default=preset_selections if preset_selections else None,
        help="Select multiple drugs to analyze all pairwise and regimen-wide interaction risks."
    )

    selected_drugs = [name_to_drug[n] for n in selected_names if n in name_to_drug]

    # Show selected summary chips
    if selected_drugs:
        cols = st.columns(min(len(selected_drugs), 4))
        for idx, drug in enumerate(selected_drugs):
            col_idx = idx % 4
            with cols[col_idx]:
                st.info(f"**{drug['name']}**\n\nID: `{drug['id']}`\n\nClass: {drug.get('class', 'N/A')}")

    # Analysis Action
    st.subheader("2. Drug Interaction Analysis")
    n = len(selected_drugs)

    if n < 2:
        st.warning("Please select at least 2 medications above to compute interaction predictions.")
        return

    num_pairs = n * (n - 1) // 2
    st.write(f"Selected **{n} medications** yielding **{num_pairs} unique drug pairs** ($n(n-1)/2$).")

    if st.button("🚀 Run Local GG-MHAN Inference", type="primary"):
        with st.spinner("Executing native neural network forward pass..."):
            t_start = time.perf_counter()
            results = engine.analyze_medication_set(selected_drugs)
            total_time_ms = (time.perf_counter() - t_start) * 1000.0

        st.session_state["results"] = results
        st.session_state["total_time_ms"] = total_time_ms
        st.session_state["analyzed_drugs"] = selected_drugs

    # Render Results if available
    if "results" in st.session_state and st.session_state.get("analyzed_drugs") == selected_drugs:
        results = st.session_state["results"]
        total_time_ms = st.session_state["total_time_ms"]

        st.success(f"Inference completed in **{total_time_ms:.1f} ms** ({total_time_ms / max(num_pairs, 1):.2f} ms per pair).")

        # Summary Metrics
        pos_count = sum(1 for r in results if r["predicted_interaction"])
        verified_count = sum(1 for r in results if r.get("is_verified_clinical", False))
        max_prob = max(r["predicted_probability"] for r in results) if results else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Evaluated Pairs", num_pairs)
        m2.metric("Predicted Interactions (p ≥ 0.5)", f"{pos_count} / {num_pairs}")
        m3.metric("Confirmed DrugBank Pairs", f"{verified_count} / {num_pairs}")
        m4.metric("Avg Latency / Pair", f"{total_time_ms / max(num_pairs, 1):.2f} ms")

        # Visualizations (Tabs)
        st.subheader("3. Visualizations & Network Topology")
        tab_graph, tab_matrix, tab_table = st.tabs(["🌐 Interaction Network Graph", "📊 Probability Matrix Heatmap", "📋 Detailed Results Table"])

        with tab_graph:
            threshold = st.slider("Graph Edge Probability Threshold:", 0.0, 1.0, 0.5, 0.05)
            fig_network = plot_interaction_network(selected_drugs, results, probability_threshold=threshold)
            st.pyplot(fig_network)

        with tab_matrix:
            fig_matrix = plot_interaction_matrix(selected_drugs, results)
            st.pyplot(fig_matrix)

        with tab_table:
            df_display = pd.DataFrame([
                {
                    "Drug A": r["drug_a_name"],
                    "Drug A Class": r["drug_a_class"],
                    "Drug B": r["drug_b_name"],
                    "Drug B Class": r["drug_b_class"],
                    "Clinical Evidence": "⭐ Verified DrugBank ADE" if r.get("is_verified_clinical", False) else "In-Silico Query",
                    "Model Score (Logit)": f"{r['raw_logit']:.4f}",
                    "Model Probability": f"{r['predicted_probability'] * 100:.2f}%",
                    "Research Prediction": "⚠️ Predicted Interaction" if r["predicted_interaction"] else "✅ No Interaction",
                    "Latency (ms)": f"{r['latency_ms']:.2f}"
                }
                for r in results
            ])
            st.dataframe(df_display, use_container_width=True)

        # Export Section
        st.subheader("4. Export Scientific Results")
        exp_col1, exp_col2 = st.columns(2)

        # CSV Export
        csv_data = pd.DataFrame(results).to_csv(index=False)
        with exp_col1:
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv_data,
                file_name=f"ggmhan_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

        # JSON Export
        export_payload = {
            "model": "GG-MHAN",
            "timestamp": datetime.datetime.now().isoformat(),
            "selected_drugs": [d["name"] for d in selected_drugs],
            "total_pairs": len(results),
            "total_inference_time_ms": total_time_ms,
            "disclaimer": "Academic research prototype only. Not for clinical decision-making.",
            "results": results
        }
        json_data = json.dumps(export_payload, indent=2)
        with exp_col2:
            st.download_button(
                label="📥 Download Results as JSON",
                data=json_data,
                file_name=f"ggmhan_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )


if __name__ == "__main__":
    main()

