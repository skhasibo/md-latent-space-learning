"""
Main execution script for comparative latent space learning.

This script runs the complete workflow for comparing PCA, Autoencoder (AE),
and Variational Autoencoder (VAE) using molecular dynamics-derived structural
features. The pipeline performs data preprocessing, model training,
quantitative evaluation, and visualization of learned latent spaces.
"""


import os
import random
import torch
import numpy as np
from src.preprocess import prepare_data
from src.models import Autoencoder, VAE
from src.train import train_model
from src.evaluate import evaluate_metrics
from src.visualize import plot_latent_spaces, plot_loss_curves

def set_seeds(seed=42):
    """Enforces reproducibility across all random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Forces deterministic algorithmic behavior on the GPU
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main():
    print("=== Initializing Deep Representation Learning Pipeline ===")
    
    # 1. Enforce reproducibility and ensure directories exist
    set_seeds(42)
    os.makedirs("models", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    
    data_path = "data/sample_dataset.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}. Please add your dataset.")
        
    # 2. Pipeline preparation
    train_loader, val_loader, X_all, labels, X_train, X_val = prepare_data(data_path)
    input_dim = X_all.shape[1]
    
    # 3. Build model instances
    ae = Autoencoder(input_dim)
    vae = VAE(input_dim)
    
    # 4. Execute training runs
    print("\n[1/3] Optimizing Deterministic Autoencoder...")
    ae_train_loss, ae_val_loss = train_model(
        ae, train_loader, val_loader, is_vae=False, model_path="models/ae_model.pt"
    )
    
    print("\n[2/3] Optimizing Probabilistic Variational Autoencoder...")
    vae_train_loss, vae_val_loss = train_model(
        vae, train_loader, val_loader, is_vae=True, model_path="models/vae_model.pt"
    )
    
    # 5. Run cross-validation evaluations
    print("\n[3/3] Running final comparative assessments...")
    mse_metrics, pca_model = evaluate_metrics(X_train, X_val, ae, vae)
    
    # Professional logging summary
    print("\n=============================================")
    print(" Comparative Reconstruction Performance")
    print("=============================================")
    print(f"{'Method':<20} | {'Validation MSE':<15}")
    print("---------------------------------------------")
    print(f"{'PCA':<20} | {mse_metrics['PCA']:<15.4f}")
    print(f"{'Autoencoder':<20} | {mse_metrics['AE']:<15.4f}")
    print(f"{'Variational AE':<20} | {mse_metrics['VAE']:<15.4f}")
    print("=============================================\n")
    
    # 6. Output figures
    print("Exporting analysis charts to figures/ directory...")
    plot_latent_spaces(X_all, labels, pca_model, ae, vae, "figures/latent_comparisons.png")
    plot_loss_curves(ae_train_loss, ae_val_loss, "Autoencoder", "figures/ae_loss.png")
    plot_loss_curves(vae_train_loss, vae_val_loss, "VAE", "figures/vae_loss.png")
    print("Execution complete. Check the 'figures/' and 'models/' directories.")

if __name__ == "__main__":
    main()
