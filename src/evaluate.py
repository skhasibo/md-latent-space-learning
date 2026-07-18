"""
Model evaluation utilities for latent representation learning.

This module compares the reconstruction performance of PCA, Autoencoder (AE),
and Variational Autoencoder (VAE) using the validation dataset. Reconstruction
error (Mean Squared Error, MSE) provides a quantitative measure of how well each
method preserves the original molecular dynamics-derived structural features.
"""



import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

def evaluate_metrics(X_train, X_val, ae_model, vae_model):
    metrics = {}
    
    # 1. PCA MSE Evaluation
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    X_val_pca_recon = pca.inverse_transform(X_val_pca)
    metrics['PCA'] = np.mean((X_val - X_val_pca_recon) ** 2)
    
    # Convert validation set to tensor
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    mse_criterion = nn.MSELoss()
    
    # 2. Autoencoder MSE Evaluation
    ae_model.eval()
    with torch.no_grad():
        _, ae_recon = ae_model(X_val_tensor)
        metrics['AE'] = mse_criterion(ae_recon, X_val_tensor).item()
        
    # 3. VAE MSE Evaluation
    vae_model.eval()
    with torch.no_grad():
        mu, _, vae_recon = vae_model(X_val_tensor)
        metrics['VAE'] = mse_criterion(vae_recon, X_val_tensor).item()
        
    return metrics, pca
