import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import plotly.express as px
import plotly.graph_objects as go
from dataclasses import dataclass
import tempfile
import os

# Setup paths
PROJECT_ROOT = Path.cwd()
sys.path.append(str(PROJECT_ROOT))

# Import your modules
from molecule_generator import (
    EvolutionConfig, 
    MolecularEvolution, 
    GenericPredictor,
    PREDICTOR_PATHS
)
from data_prep import df

# Page config
st.set_page_config(
    page_title="Molecular Evolution for Fuel Design",
    page_icon="🧬",
    layout="wide"
)

# Title and description
st.title("🧬 Molecular Evolution for Fuel Design")
st.markdown("""
This app uses genetic algorithms to design fuel molecules with desired properties.
Specify your target **Cetane Number (CN)** and optimization objectives, then let evolution find optimal candidates.
""")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")

target_cn = st.sidebar.number_input(
    "Target Cetane Number (CN)",
    min_value=40.0,
    max_value=100.0,
    value=50.0,
    step=1.0,
    help="The desired cetane number for the fuel molecules"
)

minimize_ysi = st.sidebar.checkbox(
    "Minimize Yield Sooting Index (YSI)",
    value=True,
    help="Multi-objective optimization: minimize both CN error and YSI"
)

st.sidebar.markdown("---")
st.sidebar.subheader("🔬 Advanced Settings")

generations = st.sidebar.slider(
    "Number of Generations",
    min_value=3,
    max_value=15,
    value=6,
    help="More generations = better results but longer runtime"
)

population_size = st.sidebar.slider(
    "Population Size",
    min_value=50,
    max_value=200,
    value=100,
    step=25,
    help="Number of molecules in each generation"
)

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Property Filters")

use_bp_filter = st.sidebar.checkbox("Filter by Boiling Point", value=True)
if use_bp_filter:
    col1, col2 = st.sidebar.columns(2)
    min_bp = col1.number_input("Min BP (°C)", value=60.0)
    max_bp = col2.number_input("Max BP (°C)", value=250.0)
else:
    min_bp, max_bp = 60.0, 250.0

use_density_filter = st.sidebar.checkbox("Filter by Density", value=True)
if use_density_filter:
    min_density = st.sidebar.number_input("Min Density (kg/m³)", value=720.0)
else:
    min_density = 720.0

use_lhv_filter = st.sidebar.checkbox("Filter by Lower Heating Value", value=True)
if use_lhv_filter:
    min_lhv = st.sidebar.number_input("Min LHV (MJ/kg)", value=30.0)
else:
    min_lhv = 30.0

use_viscosity_filter = st.sidebar.checkbox("Filter by Dynamic Viscosity", value=True)
if use_viscosity_filter:
    col1, col2 = st.sidebar.columns(2)
    min_visc = col1.number_input("Min Visc (cP)", value=0.0)
    max_visc = col2.number_input("Max Visc (cP)", value=2.0)
else:
    min_visc, max_visc = 0.0, 2.0

# Warning for low CN
if target_cn < 45:
    st.warning("⚠️ Target CN is quite low. Optimization may be challenging. Consider using a higher target for better results.")

# Create tabs for different views
tab1, tab2, tab3, tab4 = st.tabs(["🚀 Run Evolution", "📊 Results", "📈 Visualizations", "ℹ️ About"])

with tab1:
    st.header("Run Evolutionary Algorithm")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.metric("Target CN", f"{target_cn:.1f}")
    with col2:
        st.metric("Generations", generations)
    with col3:
        st.metric("Population", population_size)
    
    st.markdown("---")
    
    if st.button("🧬 Start Evolution", type="primary", use_container_width=True):
        # Create config
        config = EvolutionConfig(
            target_cn=target_cn,
            minimize_ysi=minimize_ysi,
            generations=generations,
            population_size=population_size,
            min_bp=min_bp,
            max_bp=max_bp,
            min_density=min_density,
            min_lhv=min_lhv,
            min_dynamic_viscosity=min_visc,
            max_dynamic_viscosity=max_visc,
            use_bp_filter=use_bp_filter,
            use_density_filter=use_density_filter,
            use_lhv_filter=use_lhv_filter,
            use_dynamic_viscosity_filter=use_viscosity_filter
        )
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            status_text.text("🔄 Initializing molecular evolution...")
            
            # Run evolution with progress updates
            evolution = MolecularEvolution(config)
            
            # Initialize population
            status_text.text("🧪 Creating initial population...")
            progress_bar.progress(10)
            
            df_bins = pd.qcut(df["cn"], q=30)
            initial_smiles = (
                df.groupby(df_bins)
                .apply(lambda x: x.sample(20, random_state=42))
                .reset_index(drop=True)["SMILES"]
                .tolist()
            )
            
            init_count = evolution.initialize_population(initial_smiles)
            
            if init_count == 0:
                st.error("❌ No valid initial molecules found. Please adjust your filters.")
            else:
                st.success(f"✅ Initial population: {init_count} molecules")
                
                # Run evolution
                status_text.text("🧬 Running evolutionary algorithm...")
                
                # Manual generation loop with progress updates
                for gen in range(1, config.generations + 1):
                    progress = 10 + int((gen / config.generations) * 85)
                    progress_bar.progress(progress)
                    status_text.text(f"🧬 Generation {gen}/{config.generations}")
                    
                    # Log generation stats
                    evolution._log_generation_stats(gen)
                    
                    # Get survivors and generate offspring
                    survivors = evolution.population.get_survivors()
                    offspring = evolution._generate_offspring(survivors)
                    
                    # Create new population
                    from molecule_generator import Population
                    new_pop = Population(config)
                    new_pop.add_molecules(survivors + offspring)
                    evolution.population = new_pop
                
                # Generate results
                status_text.text("📊 Generating results...")
                progress_bar.progress(95)
                
                final_df, pareto_df = evolution._generate_results()
                
                # Store in session state
                st.session_state['final_df'] = final_df
                st.session_state['pareto_df'] = pareto_df
                st.session_state['config'] = config
                st.session_state['evolution_complete'] = True
                
                progress_bar.progress(100)
                status_text.text("✅ Evolution complete!")
                
                st.success(f"🎉 Found {len(final_df)} candidate molecules!")
                
                if minimize_ysi and not pareto_df.empty:
                    st.info(f"🎯 Pareto front contains {len(pareto_df)} optimal solutions")
                
        except Exception as e:
            st.error(f"❌ Error during evolution: {str(e)}")
            st.exception(e)

with tab2:
    st.header("📊 Results")
    
    if 'evolution_complete' in st.session_state and st.session_state['evolution_complete']:
        final_df = st.session_state['final_df']
        pareto_df = st.session_state['pareto_df']
        config = st.session_state['config']
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            best_cn_error = final_df['cn_error'].min()
            st.metric("Best CN Error", f"{best_cn_error:.3f}")
        
        with col2:
            avg_cn_error = final_df['cn_error'].mean()
            st.metric("Avg CN Error", f"{avg_cn_error:.3f}")
        
        if config.minimize_ysi and 'ysi' in final_df.columns:
            with col3:
                best_ysi = final_df['ysi'].min()
                st.metric("Best YSI", f"{best_ysi:.3f}")
            
            with col4:
                pareto_size = len(pareto_df)
                st.metric("Pareto Front Size", pareto_size)
        
        st.markdown("---")
        
        # Best candidates table
        st.subheader("🏆 Top 20 Candidates")
        
        display_cols = ['rank', 'smiles', 'cn', 'cn_error']
        if config.minimize_ysi and 'ysi' in final_df.columns:
            display_cols.append('ysi')
        if 'bp' in final_df.columns:
            display_cols.append('bp')
        if 'density' in final_df.columns:
            display_cols.append('density')
        if 'lhv' in final_df.columns:
            display_cols.append('lhv')
        if 'dynamic_viscosity' in final_df.columns:
            display_cols.append('dynamic_viscosity')
        
        st.dataframe(
            final_df[display_cols].head(20),
            use_container_width=True,
            hide_index=True
        )
        
        # Pareto front
        if config.minimize_ysi and not pareto_df.empty:
            st.markdown("---")
            st.subheader("🎯 Pareto Front")
            st.markdown("*Molecules that are not dominated by any other molecule*")
            
            st.dataframe(
                pareto_df[display_cols].head(20),
                use_container_width=True,
                hide_index=True
            )
        
        # Download buttons
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            csv_final = final_df.to_csv(index=False)
            st.download_button(
                label="📥 Download All Results (CSV)",
                data=csv_final,
                file_name="final_population.csv",
                mime="text/csv"
            )
        
        if config.minimize_ysi and not pareto_df.empty:
            with col2:
                csv_pareto = pareto_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Pareto Front (CSV)",
                    data=csv_pareto,
                    file_name="pareto_front.csv",
                    mime="text/csv"
                )
    else:
        st.info("👈 Run the evolution algorithm in the 'Run Evolution' tab to see results here.")

with tab3:
    st.header("📈 Visualizations")
    
    if 'evolution_complete' in st.session_state and st.session_state['evolution_complete']:
        final_df = st.session_state['final_df']
        pareto_df = st.session_state['pareto_df']
        config = st.session_state['config']
        
        # CN Error Distribution
        st.subheader("Cetane Number Error Distribution")
        fig1 = px.histogram(
            final_df,
            x='cn_error',
            nbins=50,
            title='Distribution of CN Errors',
            labels={'cn_error': 'CN Error', 'count': 'Number of Molecules'}
        )
        fig1.add_vline(x=config.target_cn, line_dash="dash", line_color="red", 
                      annotation_text="Target")
        st.plotly_chart(fig1, use_container_width=True)
        
        # Multi-objective plot
        if config.minimize_ysi and 'ysi' in final_df.columns:
            st.subheader("Multi-Objective Optimization: CN Error vs YSI")
            
            fig2 = go.Figure()
            
            # All molecules
            fig2.add_trace(go.Scatter(
                x=final_df['cn_error'],
                y=final_df['ysi'],
                mode='markers',
                name='All Molecules',
                marker=dict(size=6, opacity=0.5, color='lightblue'),
                text=final_df['smiles'],
                hovertemplate='<b>SMILES:</b> %{text}<br>' +
                              '<b>CN Error:</b> %{x:.3f}<br>' +
                              '<b>YSI:</b> %{y:.3f}<br>'
            ))
            
            # Pareto front
            if not pareto_df.empty:
                fig2.add_trace(go.Scatter(
                    x=pareto_df['cn_error'],
                    y=pareto_df['ysi'],
                    mode='markers',
                    name='Pareto Front',
                    marker=dict(size=10, color='red', symbol='star'),
                    text=pareto_df['smiles'],
                    hovertemplate='<b>SMILES:</b> %{text}<br>' +
                                  '<b>CN Error:</b> %{x:.3f}<br>' +
                                  '<b>YSI:</b> %{y:.3f}<br>'
                ))
            
            fig2.update_layout(
                xaxis_title='CN Error',
                yaxis_title='Yield Sooting Index (YSI)',
                title='Pareto Front Analysis',
                hovermode='closest'
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        
        # Property correlations
        if len(final_df) > 0:
            st.subheader("Property Correlations")
            
            # Select numeric columns for correlation
            numeric_cols = final_df.select_dtypes(include=[np.number]).columns.tolist()
            if 'rank' in numeric_cols:
                numeric_cols.remove('rank')
            
            if len(numeric_cols) > 1:
                corr_matrix = final_df[numeric_cols].corr()
                
                fig3 = px.imshow(
                    corr_matrix,
                    labels=dict(color="Correlation"),
                    x=corr_matrix.columns,
                    y=corr_matrix.columns,
                    color_continuous_scale='RdBu_r',
                    zmin=-1, zmax=1
                )
                fig3.update_layout(title='Property Correlation Matrix')
                st.plotly_chart(fig3, use_container_width=True)
        
    else:
        st.info("👈 Run the evolution algorithm to see visualizations here.")

with tab4:
    st.header("ℹ️ About This App")
    
    st.markdown("""
    ### Molecular Evolution for Fuel Design
    
    This application uses **genetic algorithms** to design fuel molecules with desired properties.
    The algorithm evolves a population of molecules over multiple generations, selecting and mutating
    the best candidates to optimize for target properties.
    
    #### Key Features:
    
    - **Target Optimization**: Design molecules with specific Cetane Number (CN) values
    - **Multi-Objective**: Optionally minimize Yield Sooting Index (YSI) alongside CN error
    - **Pareto Optimization**: Find trade-off solutions between competing objectives
    - **Property Filters**: Ensure molecules meet practical constraints (boiling point, density, etc.)
    
    #### How It Works:
    
    1. **Initialization**: Start with a diverse set of molecules from the training database
    2. **Selection**: Choose the best molecules based on fitness (CN error and optionally YSI)
    3. **Mutation**: Generate new molecules by modifying chemical structures using CREM
    4. **Evaluation**: Predict properties using trained machine learning models
    5. **Iteration**: Repeat for multiple generations to find optimal solutions
    
    #### Machine Learning Models:
    
    The app uses trained models to predict:
    - Cetane Number (CN)
    - Yield Sooting Index (YSI)
    - Boiling Point (BP)
    - Density
    - Lower Heating Value (LHV)
    - Dynamic Viscosity
    
    #### Tips for Best Results:
    
    - Use realistic target CN values (45-70 for diesel fuels)
    - Run more generations for better optimization (but longer runtime)
    - Enable property filters to ensure practical molecules
    - Multi-objective optimization finds diverse trade-off solutions
    
    ---
    
    **Developed using**: Streamlit, RDKit, scikit-learn, CREM
    
    **Data**: Fuel property database with experimental measurements
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit | Powered by Genetic Algorithms</p>
    </div>
    """,
    unsafe_allow_html=True
)