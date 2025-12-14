import os
import sys
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import random
from rdkit import Chem
from crem.crem import mutate_mol
from sklearn.base import BaseEstimator, RegressorMixin
from joblib import Parallel, delayed
from huggingface_hub import hf_hub_download
from shared_features import featurize_df, FeatureSelector
import tempfile
from data_prep import load_data

# === Hugging Face Model Repository IDs ===
MODEL_REPOS = {
    'cn': 'SalZa2004/Cetane_Number_Predictor',
    'ysi': 'SalZa2004/YSI_Predictor',
    'bp': 'SalZa2004/Boiling_Point_Predictor',
    'density': 'SalZa2004/Density_Predictor',
    'lhv': 'SalZa2004/LHV_Predictor',
    'dynamic_viscosity': 'SalZa2004/Dynamic_Viscosity_Predictor'
}

def download_model_from_hf(property_name: str) -> Path:
    """Download model artifacts from Hugging Face Hub."""
    repo_id = MODEL_REPOS.get(property_name)
    if not repo_id:
        raise ValueError(f"Unknown property: {property_name}")
    
    cache_dir = Path(tempfile.gettempdir()) / "fuel_models"
    cache_dir.mkdir(exist_ok=True)
    
    model_dir = cache_dir / property_name
    model_dir.mkdir(exist_ok=True)
    
    print(f"  → Downloading {property_name} model from {repo_id}...")
    
    try:
        # Download model.joblib
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename="model.joblib",
            cache_dir=str(cache_dir)
        )
        
        # Download selector.joblib
        selector_path = hf_hub_download(
            repo_id=repo_id,
            filename="selector.joblib",
            cache_dir=str(cache_dir)
        )
        
        # Copy to expected location
        import shutil
        shutil.copy(model_path, model_dir / "model.joblib")
        shutil.copy(selector_path, model_dir / "selector.joblib")
        
        print(f"  ✓ {property_name} model downloaded successfully")
        return model_dir
        
    except Exception as e:
        print(f"  ✗ Error downloading {property_name} model: {e}")
        raise




# === Load Initial Database ===
def load_initial_database():
    """Load initial molecule database."""
    # Sample diesel-like molecules for initial population
    sample_smiles = [
        "CCCCCCCCCCCCCCCC",  # n-hexadecane (cetane)
        "CC(C)CCCCCCCCCCCCC",  # isocetane
        "CCCCCCCCCCCCC",  # n-tridecane
        "CCCCCCCCCCCCCC",  # n-tetradecane
        "CCCCCCCCCCCCCCC",  # n-pentadecane
        "CCCCCCCCCCCCCCCCCC",  # n-octadecane
        "CCCCCCCCCCCC",  # n-dodecane
        "CC(C)CCCCCCCCCCCC",  # 2-methylpentadecane
        "CCCCC(C)CCCCCCCCCC",  # 6-methylpentadecane
        "CCCCCCCC(C)CCCCCCC",  # 9-methylpentadecane
        "CC(C)CCCCCCCCCC",  # 2-methyltridecane
        "CCCCCCCCCCCCCCCCCCCC",  # n-eicosane
        "CCC(C)CCCCCCCCCCC",  # 3-methylpentadecane
        "CCCCCC(C)CCCCCCCCC",  # 7-methylpentadecane
        "CCCCCCCCCCC",  # n-undecane
    ]
    return pd.DataFrame({"SMILES": sample_smiles})

df = load_data()


class GenericPredictor:
    """Generic predictor that works for any property model."""
    
    def __init__(self, model_dir: Path, property_name: str):
        """
        Initialize predictor from a model directory.
        
        Args:
            model_dir: Path to the model directory
            property_name: Name of the property (for display purposes)
        """
        print(f"Loading {property_name} Predictor...")
        
        model_path = model_dir / "model.joblib"
        selector_path = model_dir / "selector.joblib"
        
        # Load artifacts
        self.model = joblib.load(model_path)
        self.selector = FeatureSelector.load(selector_path)
        self.property_name = property_name
        
        print(f"✓ {property_name} Predictor ready!")
    
    def predict(self, smiles_list):
        """Inference on a list of SMILES strings."""
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        
        X_full = featurize_df(smiles_list, return_df=False)
        
        if X_full is None:
            print(f"⚠ Warning: No valid molecules found for {self.property_name}!")
            return []
        
        X_selected = self.selector.transform(X_full)
        predictions = self.model.predict(X_selected)
        return predictions.tolist()


@dataclass
class EvolutionConfig:
    """Configuration for evolutionary algorithm."""
    target_cn: float
    minimize_ysi: bool = True
    generations: int = 6
    population_size: int = 50
    mutations_per_parent: int = 5
    survivor_fraction: float = 0.5  
    min_bp: float = 60
    max_bp: float = 250
    min_dynamic_viscosity: float = 0.0
    max_dynamic_viscosity: float = 2.0
    min_density: float = 720
    min_lhv: float = 30
    use_bp_filter: bool = True
    use_density_filter: bool = True
    use_lhv_filter: bool = True
    use_dynamic_viscosity_filter: bool = True
    batch_size: int = 200
    max_offspring_attempts: int = 10
    n_jobs: int = -1
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if self.target_cn < 0:
            raise ValueError("target_cn must be positive")
        if not 0 < self.survivor_fraction < 1:
            raise ValueError("survivor_fraction must be between 0 and 1")
        if self.min_bp >= self.max_bp:
            raise ValueError("min_bp must be less than max_bp")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")


@dataclass
class Molecule:
    """Represents a molecule with its properties."""
    smiles: str
    cn: float
    cn_error: float
    bp: Optional[float] = None
    ysi: Optional[float] = None
    density: Optional[float] = None
    lhv: Optional[float] = None
    dynamic_viscosity: Optional[float] = None
    _mol_cache: Optional[Chem.Mol] = field(default=None, repr=False, compare=False)
    
    def get_mol(self) -> Optional[Chem.Mol]:
        """Get cached RDKit Mol object to avoid repeated conversions."""
        if self._mol_cache is None:
            self._mol_cache = Chem.MolFromSmiles(self.smiles)
        return self._mol_cache
    
    def dominates(self, other: 'Molecule') -> bool:
        """Check if this molecule Pareto-dominates another."""
        better_cn = self.cn_error <= other.cn_error
        better_ysi = self.ysi <= other.ysi if self.ysi is not None else True
        strictly_better = (self.cn_error < other.cn_error or 
                          (self.ysi is not None and self.ysi < other.ysi))
        return better_cn and better_ysi and strictly_better
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for DataFrame creation."""
        return {k: v for k, v in asdict(self).items() 
                if v is not None and k != '_mol_cache'}


class PropertyPredictor:
    """Handles batch prediction for all molecular properties with caching."""
    
    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.predictors = {}
        self.prediction_cache: Dict[str, Dict[str, Optional[float]]] = {}
        
        # Download and initialize predictors from HF
        print("\n📦 Downloading models from Hugging Face...\n")
        
        # Always need CN predictor
        try:
            cn_dir = download_model_from_hf("cn")
            self.predictors['cn'] = GenericPredictor(cn_dir, 'Cetane Number')
        except Exception as e:
            raise RuntimeError(f"Failed to load CN predictor: {e}")
        
        # Conditional predictors
        if config.minimize_ysi:
            try:
                ysi_dir = download_model_from_hf("ysi")
                self.predictors['ysi'] = GenericPredictor(ysi_dir, 'YSI')
            except Exception as e:
                print(f"⚠️ YSI predictor not available: {e}")
        
        if config.use_bp_filter:
            try:
                bp_dir = download_model_from_hf("bp")
                self.predictors['bp'] = GenericPredictor(bp_dir, 'Boiling Point')
            except Exception as e:
                print(f"⚠️ BP predictor not available: {e}")
        
        if config.use_density_filter:
            try:
                density_dir = download_model_from_hf("density")
                self.predictors['density'] = GenericPredictor(density_dir, 'Density')
            except Exception as e:
                print(f"⚠️ Density predictor not available: {e}")
        
        if config.use_lhv_filter:
            try:
                lhv_dir = download_model_from_hf("lhv")
                self.predictors['lhv'] = GenericPredictor(lhv_dir, 'Lower Heating Value')
            except Exception as e:
                print(f"⚠️ LHV predictor not available: {e}")
        
        if config.use_dynamic_viscosity_filter:
            try:
                dv_dir = download_model_from_hf("dynamic_viscosity")
                self.predictors['dynamic_viscosity'] = GenericPredictor(dv_dir, 'Dynamic Viscosity')
            except Exception as e:
                print(f"⚠️ Dynamic viscosity predictor not available: {e}")
        
        print("\n✅ All models loaded successfully!\n")
    
    def _safe_predict(self, predictions: List) -> List[Optional[float]]:
        """Safely convert predictions, handling None/NaN/inf values."""
        return [
            float(pred) if pred is not None and np.isfinite(pred) else None
            for pred in predictions
        ]
    
    def _predict_batch(self, property_name: str, smiles_list: List[str]) -> List[Optional[float]]:
        """Generic batch prediction method."""
        predictor = self.predictors.get(property_name)
        if not smiles_list or predictor is None:
            return [None] * len(smiles_list)
        
        try:
            predictions = predictor.predict(smiles_list)
            return self._safe_predict(predictions)
        except Exception as e:
            print(f"⚠️  Warning: {property_name.upper()} prediction failed: {e}")
            return [None] * len(smiles_list)
    
    def predict_all_properties(self, smiles_list: List[str]) -> Dict[str, List[Optional[float]]]:
        """Predict all properties for a batch of SMILES with caching."""
        # Separate cached and uncached SMILES
        cached_smiles = []
        uncached_smiles = []
        uncached_indices = []
        
        for i, smiles in enumerate(smiles_list):
            if smiles in self.prediction_cache:
                cached_smiles.append(smiles)
            else:
                uncached_smiles.append(smiles)
                uncached_indices.append(i)
        
        # Initialize results dictionary
        results = {prop: [None] * len(smiles_list) 
                  for prop in ['cn', 'ysi', 'bp', 'density', 'lhv', 'dynamic_viscosity']
                  if prop in self.predictors}
        
        # Fill in cached predictions
        for i, smiles in enumerate(smiles_list):
            if smiles in self.prediction_cache:
                cached_props = self.prediction_cache[smiles]
                for prop in results:
                    results[prop][i] = cached_props.get(prop)
        
        # Predict uncached SMILES
        if uncached_smiles:
            uncached_predictions = {
                prop: self._predict_batch(prop, uncached_smiles)
                for prop in results.keys()
            }
            
            # Store in cache and fill results
            for local_idx, global_idx in enumerate(uncached_indices):
                smiles = smiles_list[global_idx]
                self.prediction_cache[smiles] = {}
                
                for prop in results:
                    value = uncached_predictions[prop][local_idx]
                    self.prediction_cache[smiles][prop] = value
                    results[prop][global_idx] = value
        
        return results
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics for monitoring."""
        return {
            "cached_molecules": len(self.prediction_cache),
            "cache_size_bytes": sys.getsizeof(self.prediction_cache)
        }


class Population:
    """Manages the population of molecules."""
    
    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.molecules: List[Molecule] = []
        self.seen_smiles: set = set()
    
    def add_molecule(self, mol: Molecule) -> bool:
        """Add a molecule if it's not already in the population."""
        if mol.smiles in self.seen_smiles:
            return False
        self.molecules.append(mol)
        self.seen_smiles.add(mol.smiles)
        return True
    
    def add_molecules(self, molecules: List[Molecule]) -> int:
        """Add multiple molecules, return count added."""
        return sum(self.add_molecule(mol) for mol in molecules)
    
    def pareto_front(self) -> List[Molecule]:
        """Extract Pareto front using optimized vectorized operations."""
        if not self.config.minimize_ysi:
            return []
        
        n = len(self.molecules)
        if n == 0:
            return []
        
        # Create numpy arrays for vectorized operations
        cn_errors = np.array([m.cn_error for m in self.molecules])
        ysis = np.array([m.ysi for m in self.molecules])
        
        # Vectorized dominance check
        is_pareto = np.ones(n, dtype=bool)
        for i in range(n):
            if not is_pareto[i]:
                continue
            dominates_i = (
                (cn_errors <= cn_errors[i]) & 
                (ysis <= ysis[i]) & 
                ((cn_errors < cn_errors[i]) | (ysis < ysis[i]))
            )
            dominates_i[i] = False
            is_pareto[i] = not np.any(dominates_i)
        
        return [self.molecules[i] for i in np.where(is_pareto)[0]]
    
    def get_survivors(self) -> List[Molecule]:
        """Select survivors for the next generation."""
        target_size = int(self.config.population_size * self.config.survivor_fraction)
        
        if self.config.minimize_ysi:
            survivors = self.pareto_front()
            sort_key = lambda m: m.cn_error + m.ysi
            
            if len(survivors) > target_size:
                survivors = sorted(survivors, key=sort_key)[:target_size]
            elif len(survivors) < target_size:
                remainder = [m for m in self.molecules if m not in survivors]
                remainder = sorted(remainder, key=sort_key)
                survivors.extend(remainder[:target_size - len(survivors)])
        else:
            survivors = sorted(self.molecules, key=lambda m: m.cn_error)[:target_size]
        
        return survivors
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert population to DataFrame."""
        df = pd.DataFrame([m.to_dict() for m in self.molecules])
        
        sort_cols = ["cn_error", "ysi"] if self.config.minimize_ysi else ["cn_error"]
        df = df.sort_values(sort_cols, ascending=True)
        df.insert(0, 'rank', range(1, len(df) + 1))
        return df


class MolecularEvolution:
    """Main evolutionary algorithm coordinator with optimized performance."""
    
    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.predictor = PropertyPredictor(config)
        self.population = Population(config)
        
        # Note: CREM fragment database not available in this version
        # Mutations will use simple structural modifications
        self.REP_DB_PATH = None
        print("⚠️ CREM fragment database not available - using fallback mutation strategy\n")
    
    def _mutate_molecule(self, mol: Chem.Mol) -> List[str]:
        """Generate mutations for a molecule."""
        # Fallback mutation strategy when CREM DB is not available
        if self.REP_DB_PATH is None or not self.REP_DB_PATH.exists():
            # Simple SMILES-based mutations (add/remove CH2, branch points, etc.)
            mutants = []
            smiles = Chem.MolToSmiles(mol)
            
            # Try simple modifications
            if len(smiles) < 50:  # Don't make huge molecules
                # Add carbon
                mutants.append(smiles + "C")
                # Add methyl branch (simplified)
                if "CCC" in smiles:
                    mutants.append(smiles.replace("CCC", "CC(C)C", 1))
            
            return [m for m in mutants if m not in self.population.seen_smiles]
        
        try:
            mutants = set(mutate_mol(
                mol,
                db_name=str(self.REP_DB_PATH),
                max_size=2,
                return_mol=False
            ))
            return list(mutants - self.population.seen_smiles)
        except Exception:
            return []
    
    def _create_molecules(self, smiles_list: List[str]) -> List[Molecule]:
        """Create Molecule objects from SMILES with vectorized validation."""
        if not smiles_list:
            return []
        
        predictions = self.predictor.predict_all_properties(smiles_list)
        
        # Vectorized validation
        n = len(smiles_list)
        cn_vals = np.array(predictions.get('cn', [None] * n))
        valid_mask = ~np.isnan(cn_vals)
        
        if self.config.minimize_ysi:
            ysi_vals = np.array(predictions.get('ysi', [None] * n))
            valid_mask &= ~np.isnan(ysi_vals)
        
        if 'bp' in predictions and self.config.use_bp_filter:
            bp_vals = np.array([v if v is not None else np.nan for v in predictions['bp']])
            valid_mask &= (bp_vals >= self.config.min_bp) & (bp_vals <= self.config.max_bp)
        
        if 'density' in predictions and self.config.use_density_filter:
            density_vals = np.array([v if v is not None else np.nan for v in predictions['density']])
            valid_mask &= (density_vals > self.config.min_density)
        
        if 'lhv' in predictions and self.config.use_lhv_filter:
            lhv_vals = np.array([v if v is not None else np.nan for v in predictions['lhv']])
            valid_mask &= (lhv_vals > self.config.min_lhv)
        
        if 'dynamic_viscosity' in predictions and self.config.use_dynamic_viscosity_filter:
            dv_vals = np.array([v if v is not None else np.nan for v in predictions['dynamic_viscosity']])
            valid_mask &= (dv_vals > self.config.min_dynamic_viscosity) & (dv_vals <= self.config.max_dynamic_viscosity)
        
        # Create molecules
        molecules = []
        for i in np.where(valid_mask)[0]:
            molecules.append(Molecule(
                smiles=smiles_list[i],
                cn=predictions['cn'][i],
                cn_error=abs(predictions['cn'][i] - self.config.target_cn),
                bp=predictions.get('bp', [None]*n)[i],
                ysi=predictions.get('ysi', [None]*n)[i],
                density=predictions.get('density', [None]*n)[i],
                lhv=predictions.get('lhv', [None]*n)[i],
                dynamic_viscosity=predictions.get('dynamic_viscosity', [None]*n)[i]
            ))
        
        return molecules
    
    def initialize_population(self, initial_smiles: List[str]) -> int:
        """Initialize the population from initial SMILES."""
        print("Predicting properties for initial population...")
        molecules = self._create_molecules(initial_smiles)
        return self.population.add_molecules(molecules)
    
    def _log_generation_stats(self, generation: int):
        """Log statistics for the current generation."""
        mols = self.population.molecules
        if not mols:
            return
            
        best_cn = min(mols, key=lambda m: m.cn_error)
        avg_cn_err = np.mean([m.cn_error for m in mols])
        
        cache_stats = self.predictor.get_cache_stats()
        
        print_msg = (f"Gen {generation}/{self.config.generations} | "
                    f"Pop {len(mols)} | "
                    f"Best CN err: {best_cn.cn_error:.3f} | "
                    f"Cached: {cache_stats['cached_molecules']}")
        
        if self.config.minimize_ysi and mols[0].ysi is not None:
            best_ysi = min(mols, key=lambda m: m.ysi)
            print_msg += f" | Best YSI: {best_ysi.ysi:.3f}"
        
        print(print_msg)
    
    def _generate_offspring(self, survivors: List[Molecule]) -> List[Molecule]:
        """Generate offspring from survivors with parallel mutation."""
        target_count = self.config.population_size - len(survivors)
        max_attempts = target_count * self.config.max_offspring_attempts
        
        parents = [random.choice(survivors) for _ in range(max_attempts)]
        parent_mols = [p.get_mol() for p in parents]
        parent_mols = [m for m in parent_mols if m is not None]
        
        print(f"  → Generating mutations ({len(parent_mols)} parents)...")
        all_children_nested = Parallel(n_jobs=self.config.n_jobs, batch_size=10)(
            delayed(self._mutate_molecule)(mol) for mol in parent_mols
        )
        
        all_children = [child for children in all_children_nested for child in children]
        all_children = all_children[:target_count * 3]
        
        if all_children:
            print(f"  → Evaluating {len(all_children)} offspring...")
            new_molecules = self._create_molecules(all_children)
            all_children.clear()
            return new_molecules
        
        return []
    
    def _run_evolution_loop(self):
        """Run the main evolution loop."""
        for gen in range(1, self.config.generations + 1):
            self._log_generation_stats(gen)
            
            survivors = self.population.get_survivors()
            offspring = self._generate_offspring(survivors)
            
            new_pop = Population(self.config)
            new_pop.add_molecules(survivors + offspring)
            self.population = new_pop
    
    def _generate_results(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate final results DataFrames."""
        final_df = self.population.to_dataframe()

        if self.config.minimize_ysi and "ysi" in final_df.columns:
            final_df = final_df[
                (final_df["cn_error"] < 5) &
                (final_df["ysi"] < 50)
            ].sort_values(["cn_error", "ysi"], ascending=True)
    
            if not final_df.empty:
                final_df["rank"] = range(1, len(final_df) + 1)
        
        if self.config.minimize_ysi:
            pareto_mols = self.population.pareto_front()
            pareto_df = pd.DataFrame([m.to_dict() for m in pareto_mols])
            
            if not pareto_df.empty:
                pareto_df = pareto_df[
                    (pareto_df['cn_error'] < 5) & (pareto_df['ysi'] < 50)
                ].sort_values(["cn_error", "ysi"], ascending=True)
                if not pareto_df.empty:
                    pareto_df.insert(0, 'rank', range(1, len(pareto_df) + 1))
        else:
            pareto_df = pd.DataFrame()
        
        return final_df, pareto_df
    
    def evolve(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run the evolutionary algorithm."""
        init_count = self.initialize_population(df["SMILES"].tolist())
        if init_count == 0:
            print("❌ No valid initial molecules")
            return pd.DataFrame(), pd.DataFrame()
        
        print(f"✓ Initial population size: {init_count}\n")
        
        self._run_evolution_loop()
        
        return self._generate_results()