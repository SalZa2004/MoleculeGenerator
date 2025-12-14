import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Tuple
import sys
from shared_features import featurize_df, FeatureSelector
# Import the evolution module
from evolution_optimized import (
    MolecularEvolution, 
    EvolutionConfig, 
    PropertyPredictor,
    df  # Initial molecules database
)

st.set_page_config(
    page_title="Molecular Evolution - Fuel Optimizer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

def init_session_state():
    """Initialize session state variables."""
    if 'evolution_run' not in st.session_state:
        st.session_state.evolution_run = False
    if 'results_df' not in st.session_state:
        st.session_state.results_df = None
    if 'pareto_df' not in st.session_state:
        st.session_state.pareto_df = None
    if 'evolution_history' not in st.session_state:
        st.session_state.evolution_history = []

def create_pareto_plot(df: pd.DataFrame) -> go.Figure:
    """Create interactive Pareto front visualization."""
    if df.empty or 'cn_error' not in df.columns or 'ysi' not in df.columns:
        return None
    
    fig = go.Figure()
    
    # Add scatter plot
    fig.add_trace(go.Scatter(
        x=df['cn_error'],
        y=df['ysi'],
        mode='markers',
        marker=dict(
            size=10,
            color=df['rank'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Rank"),
            line=dict(width=1, color='white')
        ),
        text=df['smiles'],
        hovertemplate=(
            '<b>SMILES:</b> %{text}<br>'
            '<b>CN Error:</b> %{x:.3f}<br>'
            '<b>YSI:</b> %{y:.3f}<br>'
            '<extra></extra>'
        ),
        name='Molecules'
    ))
    
    fig.update_layout(
        title="Pareto Front: Cetane Number vs YSI Trade-off",
        xaxis_title="Cetane Number Error",
        yaxis_title="Yield Sooting Index (YSI)",
        hovermode='closest',
        template='plotly_white',
        height=500
    )
    
    return fig

def create_property_distribution(df: pd.DataFrame, property_col: str, title: str) -> go.Figure:
    """Create property distribution histogram."""
    if df.empty or property_col not in df.columns:
        return None
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=df[property_col],
        nbinsx=30,
        marker_color='#1f77b4',
        opacity=0.7,
        name=property_col
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title=property_col.replace('_', ' ').title(),
        yaxis_title="Count",
        template='plotly_white',
        height=400
    )
    
    return fig

def create_evolution_progress(history: List[dict]) -> go.Figure:
    """Create evolution progress chart."""
    if not history:
        return None
    
    df = pd.DataFrame(history)
    
    fig = go.Figure()
    
    # Best CN Error
    fig.add_trace(go.Scatter(
        x=df['generation'],
        y=df['best_cn_error'],
        mode='lines+markers',
        name='Best CN Error',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=8)
    ))
    
    # Average CN Error
    fig.add_trace(go.Scatter(
        x=df['generation'],
        y=df['avg_cn_error'],
        mode='lines+markers',
        name='Avg CN Error',
        line=dict(color='#ff7f0e', width=2),
        marker=dict(size=8)
    ))
    
    if 'best_ysi' in df.columns:
        # Best YSI
        fig.add_trace(go.Scatter(
            x=df['generation'],
            y=df['best_ysi'],
            mode='lines+markers',
            name='Best YSI',
            line=dict(color='#2ca02c', width=2),
            marker=dict(size=8),
            yaxis='y2'
        ))
    
    fig.update_layout(
        title="Evolution Progress Over Generations",
        xaxis_title="Generation",
        yaxis_title="Cetane Number Error",
        yaxis2=dict(
            title="YSI",
            overlaying='y',
            side='right'
        ),
        template='plotly_white',
        height=400,
        hovermode='x unified'
    )
    
    return fig

def run_evolution(config: EvolutionConfig, progress_bar, status_text):
    """Run the evolution algorithm with progress updates."""
    
    class StreamlitEvolution(MolecularEvolution):
        """Extended evolution class with Streamlit progress tracking."""
        
        def _log_generation_stats(self, generation: int):
            """Override to update Streamlit UI."""
            mols = self.population.molecules
            best_cn = min(mols, key=lambda m: m.cn_error)
            avg_cn_err = np.mean([m.cn_error for m in mols])
            
            cache_stats = self.predictor.get_cache_stats()
            
            log_dict = {
                "generation": generation,
                "best_cn_error": best_cn.cn_error,
                "population_size": len(mols),
                "avg_cn_error": avg_cn_err,
                "cached_molecules": cache_stats["cached_molecules"],
            }
            
            if self.config.minimize_ysi:
                front = self.population.pareto_front()
                best_ysi = min(mols, key=lambda m: m.ysi)
                avg_ysi = np.mean([m.ysi for m in mols])
                
                log_dict.update({
                    "best_ysi": best_ysi.ysi,
                    "pareto_size": len(front),
                    "avg_ysi": avg_ysi,
                })
            
            # Update progress
            progress = generation / self.config.generations
            progress_bar.progress(progress)
            
            status_msg = (f"Generation {generation}/{self.config.generations} | "
                         f"Best CN Error: {best_cn.cn_error:.3f} | "
                         f"Pop: {len(mols)}")
            
            if self.config.minimize_ysi:
                status_msg += f" | Best YSI: {best_ysi.ysi:.3f}"
            
            status_text.text(status_msg)
            
            # Store history
            st.session_state.evolution_history.append(log_dict)
    
    try:
        evolution = StreamlitEvolution(config)
        
        # Initialize population
        status_text.text("Initializing population...")
        init_count = evolution.initialize_population(df["SMILES"].tolist())
        
        if init_count == 0:
            st.error("❌ No valid initial molecules found!")
            return None, None
        
        status_text.text(f"✓ Initial population: {init_count} molecules")
        
        # Run evolution
        final_df, pareto_df = evolution.evolve()
        
        return final_df, pareto_df
        
    except Exception as e:
        st.error(f"Error during evolution: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return None, None

def main():
    """Main Streamlit application."""
    init_session_state()
    
    # Header
    st.markdown('<p class="main-header">🧬 Molecular Evolution for Fuel Optimization</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Design optimal fuel molecules using genetic algorithms</p>', unsafe_allow_html=True)
    
    # Sidebar Configuration
    st.sidebar.header("⚙️ Evolution Configuration")
    
    with st.sidebar.expander("🎯 Target Properties", expanded=True):
        target_cn = st.number_input(
            "Target Cetane Number",
            min_value=40.0,
            max_value=100.0,
            value=50.0,
            step=1.0,
            help="Desired cetane number for fuel molecules"
        )
        
        minimize_ysi = st.checkbox(
            "Minimize YSI (Yield Sooting Index)",
            value=True,
            help="Enable multi-objective optimization"
        )
    
    with st.sidebar.expander("🧬 Algorithm Parameters", expanded=True):
        generations = st.slider("Generations", 3, 20, 6, help="Number of evolution cycles")
        population_size = st.slider("Population Size", 20, 200, 50, help="Molecules per generation")
        survivor_fraction = st.slider("Survivor Fraction", 0.1, 0.9, 0.5, help="Fraction surviving each generation")
        mutations_per_parent = st.slider("Mutations per Parent", 1, 10, 5)
    
    with st.sidebar.expander("🔬 Property Filters", expanded=False):
        use_bp_filter = st.checkbox("Filter by Boiling Point", value=True)
        if use_bp_filter:
            col1, col2 = st.columns(2)
            min_bp = col1.number_input("Min BP (°C)", value=60.0)
            max_bp = col2.number_input("Max BP (°C)", value=250.0)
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
        
        use_visc_filter = st.checkbox("Filter by Dynamic Viscosity", value=True)
        if use_visc_filter:
            col1, col2 = st.columns(2)
            min_visc = col1.number_input("Min Viscosity", value=0.0)
            max_visc = col2.number_input("Max Viscosity", value=2.0)
        else:
            min_visc, max_visc = 0.0, 2.0
    
    # Create configuration
    config = EvolutionConfig(
        target_cn=target_cn,
        minimize_ysi=minimize_ysi,
        generations=generations,
        population_size=population_size,
        survivor_fraction=survivor_fraction,
        mutations_per_parent=mutations_per_parent,
        min_bp=min_bp,
        max_bp=max_bp,
        min_density=min_density,
        min_lhv=min_lhv,
        min_dynamic_viscosity=min_visc,
        max_dynamic_viscosity=max_visc,
        use_bp_filter=use_bp_filter,
        use_density_filter=use_density_filter,
        use_lhv_filter=use_lhv_filter,
        use_dynamic_viscosity_filter=use_visc_filter,
        batch_size=200,
        n_jobs=-1
    )
    
    # Run Evolution Button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        run_button = st.button("🚀 Run Evolution", type="primary", use_container_width=True)
    
    if run_button:
        st.session_state.evolution_history = []
        
        with st.spinner("Running molecular evolution..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            final_df, pareto_df = run_evolution(config, progress_bar, status_text)
            
            if final_df is not None:
                st.session_state.results_df = final_df
                st.session_state.pareto_df = pareto_df
                st.session_state.evolution_run = True
                st.success("✅ Evolution completed successfully!")
    
    # Display Results
    if st.session_state.evolution_run and st.session_state.results_df is not None:
        st.divider()
        st.header("📊 Results")
        
        # Evolution Progress
        if st.session_state.evolution_history:
            fig_progress = create_evolution_progress(st.session_state.evolution_history)
            if fig_progress:
                st.plotly_chart(fig_progress, use_container_width=True)
        
        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["🏆 Top Molecules", "📈 Pareto Front", "📊 Distributions", "💾 Export"])
        
        with tab1:
            st.subheader("Top 20 Molecules")
            
            display_cols = ['rank', 'smiles', 'cn', 'cn_error']
            if minimize_ysi:
                display_cols.append('ysi')
            display_cols.extend(['bp', 'density', 'lhv', 'dynamic_viscosity'])
            
            # Filter to available columns
            available_cols = [col for col in display_cols if col in st.session_state.results_df.columns]
            
            st.dataframe(
                st.session_state.results_df[available_cols].head(20),
                use_container_width=True,
                height=600
            )
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            best_mol = st.session_state.results_df.iloc[0]
            
            with col1:
                st.metric("Best CN Error", f"{best_mol['cn_error']:.3f}")
            with col2:
                st.metric("Best CN Value", f"{best_mol['cn']:.2f}")
            with col3:
                if 'ysi' in best_mol and minimize_ysi:
                    st.metric("Best YSI", f"{best_mol['ysi']:.3f}")
            with col4:
                st.metric("Total Molecules", len(st.session_state.results_df))
        
        with tab2:
            if minimize_ysi and st.session_state.pareto_df is not None and not st.session_state.pareto_df.empty:
                st.subheader("Pareto Front Analysis")
                
                fig_pareto = create_pareto_plot(st.session_state.pareto_df)
                if fig_pareto:
                    st.plotly_chart(fig_pareto, use_container_width=True)
                
                st.subheader("Pareto Front Molecules")
                st.dataframe(
                    st.session_state.pareto_df[available_cols].head(20),
                    use_container_width=True,
                    height=400
                )
            else:
                st.info("Multi-objective optimization not enabled or no Pareto front available.")
        
        with tab3:
            st.subheader("Property Distributions")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_cn = create_property_distribution(
                    st.session_state.results_df, 
                    'cn_error', 
                    'Cetane Number Error Distribution'
                )
                if fig_cn:
                    st.plotly_chart(fig_cn, use_container_width=True)
                
                if 'bp' in st.session_state.results_df.columns:
                    fig_bp = create_property_distribution(
                        st.session_state.results_df,
                        'bp',
                        'Boiling Point Distribution'
                    )
                    if fig_bp:
                        st.plotly_chart(fig_bp, use_container_width=True)
            
            with col2:
                if 'ysi' in st.session_state.results_df.columns:
                    fig_ysi = create_property_distribution(
                        st.session_state.results_df,
                        'ysi',
                        'YSI Distribution'
                    )
                    if fig_ysi:
                        st.plotly_chart(fig_ysi, use_container_width=True)
                
                if 'density' in st.session_state.results_df.columns:
                    fig_density = create_property_distribution(
                        st.session_state.results_df,
                        'density',
                        'Density Distribution'
                    )
                    if fig_density:
                        st.plotly_chart(fig_density, use_container_width=True)
        
        with tab4:
            st.subheader("Export Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                csv_final = st.session_state.results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Final Population (CSV)",
                    data=csv_final,
                    file_name="final_population.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                if minimize_ysi and st.session_state.pareto_df is not None and not st.session_state.pareto_df.empty:
                    csv_pareto = st.session_state.pareto_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Pareto Front (CSV)",
                        data=csv_pareto,
                        file_name="pareto_front.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>🧬 Molecular Evolution Platform | Built with Streamlit</p>
        <p><em>Optimize fuel molecules using genetic algorithms and machine learning</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()