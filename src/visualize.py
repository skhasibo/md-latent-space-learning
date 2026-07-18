"""
Visualization utilities for latent space learning.

This module generates publication-quality figures for comparing PCA,
Autoencoder (AE), and Variational Autoencoder (VAE) latent representations,
as well as training and validation loss curves for deep learning models.
"""


import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
import torch
import numpy as np

def plot_latent_spaces(X_all, labels, pca_model, ae_model, vae_model, save_path):
    X_tensor = torch.tensor(X_all, dtype=torch.float32)
    
    # Extract embeddings
    X_pca = pca_model.transform(X_all)
    
    ae_model.eval()
    vae_model.eval()
    with torch.no_grad():
        X_ae, _ = ae_model(X_tensor)
        X_vae_mu, _ = vae_model.encode(X_tensor)
        
    X_ae = X_ae.numpy()
    X_vae = X_vae_mu.numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['#4c72b0' if l == 0 else '#c44e52' for l in labels]
    
    # Layout components
    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.6, edgecolors='none', s=25)
    axes[0].set_title("PCA Latent Space (Linear Baseline)")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    
    axes[1].scatter(X_ae[:, 0], X_ae[:, 1], c=colors, alpha=0.6, edgecolors='none', s=25)
    axes[1].set_title("Autoencoder Latent Space (Deterministic)")
    axes[1].set_xlabel("Latent Dimension 1")
    axes[1].set_ylabel("Latent Dimension 2")
    
    axes[2].scatter(X_vae[:, 0], X_vae[:, 1], c=colors, alpha=0.6, edgecolors='none', s=25)
    axes[2].set_title("VAE Latent Space (Probabilistic)")
    axes[2].set_xlabel("Latent Dimension 1")
    axes[2].set_ylabel("Latent Dimension 2")
    
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, linestyle='--', alpha=0.3)
        
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#4c72b0', markersize=8, label='MBD6-Truncated (State 0)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#c44e52', markersize=8, label='MBD6-Docked (State 1)')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.08))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_loss_curves(train_hist, val_hist, name, save_path):
    plt.figure(figsize=(7, 4))
    plt.plot(train_hist, label='Train Loss', color='#4c72b0', lw=2)
    plt.plot(val_hist, label='Val Loss', color='#c44e52', lw=2, linestyle='--')
    plt.title(f"{name} Training History")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend(frameon=False)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
