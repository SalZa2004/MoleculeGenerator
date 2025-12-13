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

# Page config
st.set_page_config(
    page_title="Diesel Fuel Optimizer",
    page_icon="⛽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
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
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">⛽ Diesel Fuel Optimizer</p>', unsafe_allow_html=True)
st.markdown("**Generate optimized diesel fuel candidates using evolutionary algorithms**")

# Sidebar - Configuration
st.sidebar.header("⚙️ Configuration")

with st.sidebar:
    st.subheader("Target Properties")
    target_cn = st.number_input(
        "Target Cetane Number (CN)",
        min_value=40.0,
        max_value=100.0,
        value=50.0,
        step=1.0,
        help="Desired cetane number for fuel candidates"
    )
    
    minimize_ysi = st.checkbox(
        "Minimize Yield Sooting Index (YSI)",
        value=True,
        help="Optimize for lower soot emissions"
    )
    
    st.divider()
    
    st.subheader("🔬 Advanced Settings")
    
    with st.expander("Algorithm Parameters"):
        generations = st.slider(
            "Number of Generations",
            min_value=3,
            max_value=20,
            value=5,
            help="More generations = better results but slower"
        )
        
        population_size = st.slider(
            "Population Size",
            min_value=50,
            max_value=300,
            value=100,
            step=50,
            help="Larger population = more diversity"
        )
        
        mutations_per_parent = st.slider(
            "Mutations per Parent",
            min_value=3,
            max_value=10,
            value=5,
            help="Number of variations to generate per molecule"
        )
    
    with st.expander("Property Constraints"):
        use_bp_filter = st.checkbox("Filter by Boiling Point", value=True)
        if use_bp_filter:
            col1, col2 = st.columns(2)
            with col1:
                min_bp = st.number_input("Min BP (°C)", value=60.0)
            with col2:
                max_bp = st.number_input("Max BP (°C)", value=250.0)
        else:
            min_bp, max_bp = 60.0, 250.0
        
        use_density_filter = st.checkbox("Filter by Density", value=True)
        if use_density_filter:
            min_density = st.number_input("Min Density (kg/m³)", value=720.0)
        else:
            min_density = 720.0
        
        use_lhv_filter = st.checkbox("Filter by Lower Heating Value", value=True)
        if use_lhv_filter:
            min_lhv = st.number_input("Min LHV (MJ/kg)", value=30.0)
        else:
            min_lhv = 30.0

    st.divider()
    
    # Run button
    run_optimization = st.button("🚀 Run Optimization", type="primary")

# Main content
if 'results' not in st.session_state:
    st.session_state.results = None
    st.session_state.pareto = None
    st.session_state.config = None

# Show initial dataset info
if st.session_state.results is None:
    st.info("👈 Configure your optimization parameters in the sidebar and click **Run Optimization** to start!")
    
    with st.expander("ℹ️ About This Tool"):
        st.markdown("""
        This tool uses **evolutionary algorithms** to discover optimal diesel fuel candidates:
        
        1. **Define Target**: Set your desired cetane number and optimization goals
        2. **Set Constraints**: Configure property filters (boiling point, density, LHV)
        3. **Evolution**: The algorithm mutates and selects the best molecules over multiple generations
        4. **Results**: Get ranked fuel candidates optimized for your specifications
        
        **Key Metrics:**
        - **Cetane Number (CN)**: Ignition quality (higher = better ignition)
        - **Yield Sooting Index (YSI)**: Soot formation tendency (lower = cleaner)
        - **Boiling Point (BP)**: Volatility indicator
        - **Density**: Fuel density
        - **Lower Heating Value (LHV)**: Energy content
        """)
    
    # Show dataset preview
    st.subheader("📊 Initial Dataset")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Molecules", len(df))
    with col2:
        st.metric("Unique SMILES", df['SMILES'].nunique())
    with col3:
        st.metric("Properties", len(df.columns))
    
    st.dataframe(df.head(10), use_container_width=True)

# Run optimization
if run_optimization:
    # Create config
    config = EvolutionConfig(
        target_cn=target_cn,
        minimize_ysi=minimize_ysi,
        generations=generations,
        population_size=population_size,
        mutations_per_parent=mutations_per_parent,
        min_bp=min_bp,
        max_bp=max_bp,
        min_density=min_density,
        min_lhv=min_lhv,
        use_bp_filter=use_bp_filter,
        use_density_filter=use_density_filter,
        use_lhv_filter=use_lhv_filter,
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
        best_cn_error = final_df['cn_error'].min()
        st.metric(
            "Best CN Error",
            f"{best_cn_error:.4f}",
            delta=f"{-best_cn_error:.4f}",
            delta_color="inverse"
        )
    
    with col2:
        st.metric(
            "Candidates Found",
            len(final_df)
        )
    
    with col3:
        if config.minimize_ysi and 'ysi' in final_df.columns:
            best_ysi = final_df['ysi'].min()
            st.metric("Best YSI", f"{best_ysi:.2f}")
        else:
            st.metric("Runtime", f"{st.session_state.runtime:.1f}s")
    
    with col4:
        if not pareto_df.empty:
            st.metric("Pareto Front Size", len(pareto_df))
        else:
            avg_cn_error = final_df['cn_error'].mean()
            st.metric("Avg CN Error", f"{avg_cn_error:.4f}")
    
    st.divider()
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["🏆 Top Candidates", "📊 Visualizations", "🎯 Pareto Front", "📥 Download"])
    
    with tab1:
        st.subheader("Top 20 Fuel Candidates")
        
        # Prepare display columns
        display_cols = ['rank', 'smiles', 'cn', 'cn_error']
        if 'ysi' in final_df.columns:
            display_cols.append('ysi')
        if 'bp' in final_df.columns:
            display_cols.append('bp')
        if 'density' in final_df.columns:
            display_cols.append('density')
        if 'lhv' in final_df.columns:
            display_cols.append('lhv')
        
        # Display with formatting
        styled_df = final_df.head(20)[display_cols].style.background_gradient(
            subset=['cn_error'], 
            cmap='RdYlGn_r'
        )
        
        st.dataframe(styled_df, use_container_width=True, height=600)
        
        # Show best candidate details
        st.subheader("🥇 Best Candidate")
        best = final_df.iloc[0]
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.code(best['smiles'], language=None)
            st.caption("SMILES representation")
        
        with col2:
            st.write(f"**Cetane Number:** {best['cn']:.2f}")
            st.write(f"**CN Error:** {best['cn_error']:.4f}")
            if 'ysi' in best:
                st.write(f"**YSI:** {best['ysi']:.2f}")
            if 'bp' in best:
                st.write(f"**BP:** {best['bp']:.1f} °C")
            if 'density' in best:
                st.write(f"**Density:** {best['density']:.1f} kg/m³")
            if 'lhv' in best:
                st.write(f"**LHV:** {best['lhv']:.2f} MJ/kg")
    
    with tab2:
        st.subheader("Property Distributions")
        
        # CN Error distribution
        fig1 = px.histogram(
            final_df, 
            x='cn_error',
            nbins=30,
            title='Cetane Number Error Distribution',
            labels={'cn_error': 'CN Error'},
            color_discrete_sequence=['#1f77b4']
        )
        fig1.add_vline(x=target_cn, line_dash="dash", line_color="red", 
                      annotation_text="Target")
        st.plotly_chart(fig1, use_container_width=True)
        
        # Multi-property scatter
        if config.minimize_ysi and 'ysi' in final_df.columns:
            fig2 = px.scatter(
                final_df,
                x='cn_error',
                y='ysi',
                color='rank',
                size='density' if 'density' in final_df.columns else None,
                hover_data=['smiles', 'cn', 'bp'] if 'bp' in final_df.columns else ['smiles', 'cn'],
                title='CN Error vs YSI Trade-off',
                labels={'cn_error': 'CN Error', 'ysi': 'Yield Sooting Index'},
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        # Property comparison radar
        if len(final_df) > 0:
            top_5 = final_df.head(5)
            
            properties = []
            if 'cn' in top_5.columns:
                properties.append('cn')
            if 'ysi' in top_5.columns:
                properties.append('ysi')
            if 'bp' in top_5.columns:
                properties.append('bp')
            if 'density' in top_5.columns:
                properties.append('density')
            if 'lhv' in top_5.columns:
                properties.append('lhv')
            
            if len(properties) >= 3:
                fig3 = go.Figure()
                
                for idx, row in top_5.iterrows():
                    values = [row[prop] for prop in properties]
                    fig3.add_trace(go.Scatterpolar(
                        r=values,
                        theta=properties,
                        fill='toself',
                        name=f"Rank {row['rank']}"
                    ))
                
                fig3.update_layout(
                    polar=dict(radialaxis=dict(visible=True)),
                    title="Top 5 Candidates - Property Comparison",
                    showlegend=True
                )
                st.plotly_chart(fig3, use_container_width=True)
    
    with tab3:
        if config.minimize_ysi and not pareto_df.empty:
            st.subheader("🎯 Pareto-Optimal Solutions")
            st.write("These candidates represent the best trade-offs between CN accuracy and YSI.")
            
            display_cols_pareto = ['rank', 'smiles', 'cn', 'cn_error', 'ysi']
            if 'bp' in pareto_df.columns:
                display_cols_pareto.append('bp')
            if 'density' in pareto_df.columns:
                display_cols_pareto.append('density')
            if 'lhv' in pareto_df.columns:
                display_cols_pareto.append('lhv')
            
            styled_pareto = pareto_df[display_cols_pareto].style.background_gradient(
                subset=['cn_error', 'ysi'], 
                cmap='RdYlGn_r'
            )
            
            st.dataframe(styled_pareto, use_container_width=True, height=500)
            
            # Pareto front visualization
            fig_pareto = px.scatter(
                pareto_df,
                x='cn_error',
                y='ysi',
                text='rank',
                title='Pareto Front: Non-Dominated Solutions',
                labels={'cn_error': 'CN Error', 'ysi': 'Yield Sooting Index'},
                color='rank',
                size_max=15
            )
            fig_pareto.update_traces(textposition='top center')
            st.plotly_chart(fig_pareto, use_container_width=True)
        else:
            st.info("Pareto front analysis is only available when minimizing YSI.")
    
    with tab4:
        st.subheader("📥 Download Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.download_button(
                label="Download Top Candidates (CSV)",
                data=final_df.to_csv(index=False).encode('utf-8'),
                file_name=f"fuel_candidates_CN{target_cn}.csv",
                mime="text/csv"
            )
        
        with col2:
            if not pareto_df.empty:
                st.download_button(
                    label="Download Pareto Front (CSV)",
                    data=pareto_df.to_csv(index=False).encode('utf-8'),
                    file_name=f"pareto_front_CN{target_cn}.csv",
                    mime="text/csv"
                )
        
        # Configuration used
        st.subheader("Configuration Used")
        config_df = pd.DataFrame([{
            'Parameter': k,
            'Value': v
        } for k, v in asdict(config).items()])
        st.dataframe(config_df, use_container_width=True)

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>🔬 Powered by Evolutionary Algorithms | Built with Streamlit</p>
    <p>For research and educational purposes</p>
</div>
""", unsafe_allow_html=True)