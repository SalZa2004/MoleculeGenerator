"""
Model configuration for loading from Hugging Face Hub.

Instructions:
1. Upload your models to Hugging Face
2. Update the repo IDs below with your actual repository names
3. Set USE_LOCAL_MODELS=false in your environment (default)
"""

import os

# Toggle between local files and HF Hub
# Set to 'true' for local development, 'false' for deployment
USE_LOCAL_MODELS = os.getenv('USE_LOCAL_MODELS', 'false').lower() == 'true'

# ============================================================================
# HUGGING FACE MODEL REPOSITORIES
# ============================================================================
# Update these with your actual Hugging Face repository IDs
# Format: "username/repo-name" or "organization/repo-name"

HF_MODEL_REPOS = {
    'cn': "SalZa2004/Cetane_Number_Predictor",           # Example: "john-doe/cetane-predictor"
    'ysi': "SalZa2004/YSI_Predictor",         # Example: "john-doe/ysi-predictor"
    'bp': "SalZa2004/BP_Predictor",           # Example: "john-doe/bp-predictor"
    'density': "SalZa2004/Density_Predictor", # Example: "john-doe/density-predictor"
    'lhv': "SalZa2004/LHV_Predictor",         # Example: "john-doe/lhv-predictor"
}

# ============================================================================
# VALIDATION
# ============================================================================

def validate_config():
    """Validate that configuration is properly set up."""
    if not USE_LOCAL_MODELS:
        # Check if HF repos are configured
        for prop, repo in HF_MODEL_REPOS.items():
            if repo == f"SalZa2004/{prop}-predictor":
                print(f"⚠️  Warning: {prop} model repo not configured!")
                print(f"    Update HF_MODEL_REPOS['{prop}'] in model_config.py")
                return False
    return True

# Run validation on import
if __name__ != "__main__":
    if not validate_config() and not USE_LOCAL_MODELS:
        print("\n" + "="*70)
        print("❌ MODEL CONFIGURATION INCOMPLETE")
        print("="*70)
        print("\nPlease update model_config.py with your Hugging Face repository IDs.")
        print("Example: HF_MODEL_REPOS['cn'] = 'john-doe/cetane-predictor'")
        print("="*70 + "\n")