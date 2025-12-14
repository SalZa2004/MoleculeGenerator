import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
from dataclasses import asdict
import time

from shared_features import FeatureSelector

sys.modules['__main__'].FeatureSelector = FeatureSelector

# Add your project to path
PROJECT_ROOT = Path.cwd()
sys.path.append(str(PROJECT_ROOT))

# Import your evolution code
from evolution_optimized import (
    EvolutionConfig,
    MolecularEvolution,
    df  # Your initial SMILES dataset
)

# --- Initialize session state defaults ---
DEFAULTS = {
    "target_cn": 50.0,
    "minimize_ysi": True,
    "generations": 5,
    "population_size": 100,
    "mutations_per_parent": 5,
    "use_bp_filter": True,
    "min_bp": 60.0,
    "max_bp": 250.0,
    "use_density_filter": True,
    "min_density": 720.0,
    "use_lhv_filter": True,
    "min_lhv": 30.0,
    "use_dynamic_viscosity_filter": True,  # ✅ ADDED
    "min_dynamic_viscosity": 0.0,           # ✅ ADDED
    "max_dynamic_viscosity": 2.0,           # ✅ ADDED
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Initialize result-related state once
if "results" not in st.session_state:
    st.session_state.results = None
    st.session_state.pareto = None
    st.session_state.config = None
    st.session_state.runtime = None

# Page config
st.set_page_config(
    page_title="Generative Molecule Design",
    page_icon="⛽",
    layout="wide"
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-size: 1.2rem;
        padding: 0.75rem;
        border-radius: 10px;
    }
    .stButton>button:hover {
        background-color: #0d5a8f;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Header
st.markdown(
    '<p class="main-header">⛽ Generative Molecule Design</p>',
    unsafe_allow_html=True,
)
st.markdown("**Generate optimised diesel fuel candidates using Genetic Algorithm**")
st.header("⚙️ Optimization Configuration")

with st.container():
    col_main, col_adv = st.columns([2, 1])

    # === Main target controls ===
    with col_main:
        st.subheader("🎯 Target Properties")

        target_cn = st.number_input(
            "Target Cetane Number (CN)",
            min_value=40.0,
            max_value=100.0,
            value=st.session_state.target_cn,
            step=1.0,
            key="target_cn",
            help="Desired cetane number for fuel candidates",
        )

        minimize_ysi = st.checkbox(
            "Minimize Yield Sooting Index (YSI)",
            value=st.session_state.minimize_ysi,
            key="minimize_ysi",
        )

    # === Algorithm controls ===
    with col_adv:
        st.subheader("🧬 Algorithm Settings")

        generations = st.slider(
            "Generations",
            min_value=3,
            max_value=20,
            value=st.session_state.generations,
            key="generations",
        )

        population_size = st.slider(
            "Population Size",
            min_value=50,
            max_value=300,
            value=st.session_state.population_size,
            step=50,
            key="population_size",
        )

        mutations_per_parent = st.slider(
            "Mutations per Parent",
            min_value=3,
            max_value=10,
            value=st.session_state.mutations_per_parent,
            key="mutations_per_parent",
        )

    # === Property constraints ===
    with st.expander("🔬 Property Constraints", expanded=False):
        # Boiling Point
        use_bp_filter = st.checkbox(
            "Filter by Boiling Point",
            value=st.session_state.use_bp_filter,
            key="use_bp_filter",
        )
        if use_bp_filter:
            col1, col2 = st.columns(2)
            with col1:
                min_bp = st.number_input(
                    "Min BP (°C)",
                    value=st.session_state.min_bp,
                    key="min_bp",
                )
            with col2:
                max_bp = st.number_input(
                    "Max BP (°C)",
                    value=st.session_state.max_bp,
                    key="max_bp",
                )
        else:
            min_bp, max_bp = 60.0, 250.0
            st.session_state.min_bp = min_bp
            st.session_state.max_bp = max_bp

        # Density
        use_density_filter = st.checkbox(
            "Filter by Density",
            value=st.session_state.use_density_filter,
            key="use_density_filter",
        )
        min_density = (
            st.number_input(
                "Min Density (kg/m³)",
                value=st.session_state.min_density,
                key="min_density",
            )
            if use_density_filter
            else 720.0
        )
        if not use_density_filter:
            st.session_state.min_density = min_density

        # LHV
        use_lhv_filter = st.checkbox(
            "Filter by Lower Heating Value",
            value=st.session_state.use_lhv_filter,
            key="use_lhv_filter",
        )
        min_lhv = (
            st.number_input(
                "Min LHV (MJ/kg)",
                value=st.session_state.min_lhv,
                key="min_lhv",
            )
            if use_lhv_filter
            else 30.0
        )
        if not use_lhv_filter:
            st.session_state.min_lhv = min_lhv

        # ✅ ADDED: Dynamic Viscosity Filter
        use_dynamic_viscosity_filter = st.checkbox(
            "Filter by Dynamic Viscosity",
            value=st.session_state.use_dynamic_viscosity_filter,
            key="use_dynamic_viscosity_filter",
        )
        if use_dynamic_viscosity_filter:
            col1, col2 = st.columns(2)
            with col1:
                min_dynamic_viscosity = st.number_input(
                    "Min Viscosity (mPa·s)",
                    value=st.session_state.min_dynamic_viscosity,
                    key="min_dynamic_viscosity",
                )
            with col2:
                max_dynamic_viscosity = st.number_input(
                    "Max Viscosity (mPa·s)",
                    value=st.session_state.max_dynamic_viscosity,
                    key="max_dynamic_viscosity",
                )
        else:
            min_dynamic_viscosity = 0.0
            max_dynamic_viscosity = 2.0
            st.session_state.min_dynamic_viscosity = min_dynamic_viscosity
            st.session_state.max_dynamic_viscosity = max_dynamic_viscosity

    # Run button
    st.divider()

    run_optimization = st.button(
        "🚀 Run Optimization",
        type="primary",
        use_container_width=True,
    )

# Show initial dataset when no results yet
if st.session_state.results is None:
    st.subheader("📊 Initial Dataset")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Molecules", len(df))
    with col2:
        st.metric("Unique SMILES", df["SMILES"].nunique())
    with col3:
        st.metric("Properties", len(df.columns))

    st.dataframe(df.head(10), use_container_width=True)

# Run optimization
if run_optimization:
    # Create config
    config = EvolutionConfig(
        target_cn=st.session_state.target_cn,
        minimize_ysi=st.session_state.minimize_ysi,
        generations=st.session_state.generations,
        population_size=st.session_state.population_size,
        mutations_per_parent=st.session_state.mutations_per_parent,
        min_bp=st.session_state.min_bp,
        max_bp=st.session_state.max_bp,
        min_density=st.session_state.min_density,
        min_lhv=st.session_state.min_lhv,
        use_bp_filter=st.session_state.use_bp_filter,
        use_density_filter=st.session_state.use_density_filter,
        use_lhv_filter=st.session_state.use_lhv_filter,
        # ✅ ADDED: Dynamic viscosity parameters
        use_dynamic_viscosity_filter=st.session_state.use_dynamic_viscosity_filter,
        min_dynamic_viscosity=st.session_state.min_dynamic_viscosity,
        max_dynamic_viscosity=st.session_state.max_dynamic_viscosity,
    )

    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("🔬 Initializing evolutionary algorithm...")
        evolution = MolecularEvolution(config)

        status_text.text("🧬 Running optimization (this may take a few minutes)...")

        # Run evolution
        start_time = time.time()
        final_df, pareto_df = evolution.evolve()
        runtime = time.time() - start_time

        # Optional: normalize column names if needed
        final_df = final_df.rename(
            columns={
                "SMILES": "smiles",
                "CN": "cn",
                "CN_Error": "cn_error",
            }
        )
        pareto_df = pareto_df.rename(
            columns={
                "SMILES": "smiles",
                "CN": "cn",
                "CN_Error": "cn_error",
            }
        )

        progress_bar.progress(100)
        status_text.text(f"✅ Optimization complete in {runtime:.1f}s!")

        # Store results
        st.session_state.results = final_df
        st.session_state.pareto = pareto_df
        st.session_state.config = config
        st.session_state.runtime = runtime

        time.sleep(1)
        status_text.empty()
        progress_bar.empty()

    except Exception as e:
        st.error(f"❌ Optimization failed: {str(e)}")
        st.exception(e)

# Display results
if st.session_state.results is not None and not st.session_state.results.empty:
    final_df = st.session_state.results
    pareto_df = st.session_state.pareto
    config = st.session_state.config

    # Summary metrics
    st.header("📈 Optimization Results")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        best_cn_error = final_df["cn_error"].min()
        st.metric(
            "Best CN Error",
            f"{best_cn_error:.4f}",
            delta=f"{-best_cn_error:.4f}",
            delta_color="inverse",
        )

    with col2:
        st.metric("Candidates Found", len(final_df))

    with col3:
        if config.minimize_ysi and "ysi" in final_df.columns:
            best_ysi = final_df["ysi"].min()
            st.metric("Best YSI", f"{best_ysi:.2f}")
        else:
            st.metric("Runtime", f"{st.session_state.runtime:.1f}s")

    with col4:
        if pareto_df is not None and not pareto_df.empty:
            st.metric("Pareto Front Size", len(pareto_df))
        else:
            avg_cn_error = final_df["cn_error"].mean()
            st.metric("Avg CN Error", f"{avg_cn_error:.4f}")

    st.divider()

    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["🏆 Top Candidates", "🎯 Pareto Front", "📥 Download"])

    with tab1:
        st.subheader("Best Fuel Candidates")

        # ✅ FIXED: Prepare display columns including dynamic_viscosity
        display_cols = ["rank", "smiles", "cn", "cn_error"]
        if "ysi" in final_df.columns:
            display_cols.append("ysi")
        if "bp" in final_df.columns:
            display_cols.append("bp")
        if "density" in final_df.columns:
            display_cols.append("density")
        if "lhv" in final_df.columns:
            display_cols.append("lhv")
        if "dynamic_viscosity" in final_df.columns:
            display_cols.append("dynamic_viscosity")

        # Display with formatting
        styled_df = (
            final_df.head(20)[display_cols]
            .style.background_gradient(subset=["cn_error"], cmap="RdYlGn_r")
        )

        st.dataframe(styled_df, use_container_width=True, height=600)

        # Show best candidate details
        st.subheader("🥇 Best Candidate")
        best = final_df.iloc[0]

        col1, col2 = st.columns([2, 1])

        with col1:
            st.code(best["smiles"], language=None)
            st.caption("SMILES representation")

        with col2:
            st.write(f"**Cetane Number:** {best['cn']:.2f}")
            st.write(f"**CN Error:** {best['cn_error']:.4f}")
            if "ysi" in best:
                st.write(f"**YSI:** {best['ysi']:.2f}")
            if "bp" in best:
                st.write(f"**BP:** {best['bp']:.1f} °C")
            if "density" in best:
                st.write(f"**Density:** {best['density']:.1f} kg/m³")
            if "lhv" in best:
                st.write(f"**LHV:** {best['lhv']:.2f} MJ/kg")
            if "dynamic_viscosity" in best:
                st.write(f"**Viscosity:** {best['dynamic_viscosity']:.3f} mPa·s")

    with tab2:
        if config.minimize_ysi and pareto_df is not None and not pareto_df.empty:
            st.subheader("🎯 Pareto-Optimal Solutions")
            st.write(
                "These candidates represent the best trade-offs between CN accuracy and YSI."
            )

            # ✅ FIXED: Add dynamic_viscosity to pareto display
            display_cols_pareto = ["rank", "smiles", "cn", "cn_error", "ysi"]
            if "bp" in pareto_df.columns:
                display_cols_pareto.append("bp")
            if "density" in pareto_df.columns:
                display_cols_pareto.append("density")
            if "lhv" in pareto_df.columns:
                display_cols_pareto.append("lhv")
            if "dynamic_viscosity" in pareto_df.columns:
                display_cols_pareto.append("dynamic_viscosity")

            styled_pareto = pareto_df[display_cols_pareto].style.background_gradient(
                subset=["cn_error", "ysi"], cmap="RdYlGn_r"
            )

            st.dataframe(styled_pareto, use_container_width=True, height=500)

            # Pareto front visualization
            fig_pareto = px.scatter(
                pareto_df,
                x="cn_error",
                y="ysi",
                text="rank",
                title="Pareto Front: Non-Dominated Solutions",
                labels={"cn_error": "CN Error", "ysi": "Yield Sooting Index"},
                color="rank",
                size_max=15,
            )
            fig_pareto.update_traces(textposition="top center")
            st.plotly_chart(fig_pareto, use_container_width=True)
        else:
            st.info("Pareto front analysis is only available when minimizing YSI.")

    with tab3:
        st.subheader("📥 Download Results")

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                label="Download Top Candidates (CSV)",
                data=final_df.to_csv(index=False).encode("utf-8"),
                file_name=f"fuel_candidates_CN{st.session_state.target_cn}.csv",
                mime="text/csv",
            )

        with col2:
            if pareto_df is not None and not pareto_df.empty:
                st.download_button(
                    label="Download Pareto Front (CSV)",
                    data=pareto_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"pareto_front_CN{st.session_state.target_cn}.csv",
                    mime="text/csv",
                )

        # Configuration used
        st.subheader("Configuration Used")
        config_df = pd.DataFrame(
            [{"Parameter": k, "Value": v} for k, v in asdict(config).items()]
        )
        st.dataframe(config_df, use_container_width=True)

# Footer
st.divider()
st.markdown(
    """
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>🔬 Powered by Evolutionary Algorithms | Built with Streamlit</p>
    <p>For research and educational purposes</p>
</div>
""",
    unsafe_allow_html=True,
)