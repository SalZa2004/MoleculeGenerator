import streamlit as st
from pathlib import Path
import pandas as pd
import os
from shared_features import FeatureSelector, featurize_df
# -----------------------------
# OPTIONAL: Disable wandb on HF
# -----------------------------
os.environ["WANDB_MODE"] = "disabled"

# -----------------------------
# Import your existing code
# -----------------------------
from dataclasses import asdict
from main import (
    EvolutionConfig,
    MolecularEvolution
)

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Molecular Evolution Optimizer",
    layout="wide"
)

st.title("🧬 Molecular Evolution for Cetane Optimization")
st.markdown(
    """
    This app runs a **genetic algorithm** to evolve molecules towards a
    **target Cetane Number (CN)**, optionally minimizing **YSI** and
    enforcing physical constraints.
    """
)

# -----------------------------
# Sidebar: Configuration
# -----------------------------
st.sidebar.header("⚙️ Evolution Configuration")

target_cn = st.sidebar.slider(
    "Target Cetane Number (CN)",
    min_value=40.0,
    max_value=80.0,
    value=50.0,
    step=1.0
)

minimize_ysi = st.sidebar.checkbox(
    "Minimize YSI",
    value=True
)

generations = st.sidebar.slider(
    "Generations",
    min_value=1,
    max_value=20,
    value=6
)

population_size = st.sidebar.slider(
    "Population Size",
    min_value=10,
    max_value=200,
    value=50,
    step=10
)

survivor_fraction = st.sidebar.slider(
    "Survivor Fraction",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

st.sidebar.subheader("🔬 Property Filters")

use_bp_filter = st.sidebar.checkbox("Use Boiling Point filter", True)
use_density_filter = st.sidebar.checkbox("Use Density filter", True)
use_lhv_filter = st.sidebar.checkbox("Use LHV filter", True)
use_dv_filter = st.sidebar.checkbox("Use Dynamic Viscosity filter", True)

# -----------------------------
# Build config
# -----------------------------
config = EvolutionConfig(
    target_cn=target_cn,
    minimize_ysi=minimize_ysi,
    generations=generations,
    population_size=population_size,
    survivor_fraction=survivor_fraction,
    use_bp_filter=use_bp_filter,
    use_density_filter=use_density_filter,
    use_lhv_filter=use_lhv_filter,
    use_dynamic_viscosity_filter=use_dv_filter,
)

# -----------------------------
# Run button
# -----------------------------
run = st.button("🚀 Run Evolution")

if run:
    with st.spinner("Running molecular evolution... This may take several minutes."):

        evolution = MolecularEvolution(config)
        final_df, pareto_df = evolution.evolve()

    st.success("Evolution completed!")

    # -----------------------------
    # Results: Final population
    # -----------------------------
    st.header("📊 Final Population")

    if final_df.empty:
        st.warning("No valid molecules found.")
    else:
        st.dataframe(final_df, use_container_width=True)

        csv = final_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Final Population CSV",
            csv,
            "final_population.csv",
            "text/csv"
        )

    # -----------------------------
    # Results: Pareto front
    # -----------------------------
    if minimize_ysi:
        st.header("🏆 Pareto Front")

        if pareto_df.empty:
            st.info("No Pareto-optimal molecules found.")
        else:
            st.dataframe(pareto_df, use_container_width=True)

            pareto_csv = pareto_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Pareto Front CSV",
                pareto_csv,
                "pareto_front.csv",
                "text/csv"
            )

    # -----------------------------
    # Quick plots
    # -----------------------------
    if not final_df.empty:
        st.header("📈 CN Error vs YSI")

        if "ysi" in final_df.columns:
            st.scatter_chart(
                final_df,
                x="cn_error",
                y="ysi"
            )
