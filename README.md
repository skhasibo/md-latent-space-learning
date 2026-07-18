# Learning Latent Representations of Molecular Dynamics Feature Spaces

## Overview
Molecular dynamics (MD) simulations generate high-dimensional structural descriptors that are often difficult to interpret using conventional analysis alone. This repository demonstrates how classical and deep representation learning methods can be used to learn compact latent representations of MD-derived structural features.

As a representative example, the workflow compares Principal Component Analysis (PCA), a deterministic Autoencoder (AE), and a Variational Autoencoder (VAE) using structural descriptors extracted from molecular dynamics simulations of the human copper transporter ATP7B.

The objective is to evaluate how different latent-space learning approaches capture conformational heterogeneity and distinguish experimentally observed structural states.

## Biological System
The example dataset is derived from molecular dynamics simulations initiated from two experimentally determined ATP7B cryo-EM structures:
*   **State 0:** MBD6-Truncated ATP7B (PDB: 7XUN)
*   **State 1:** MBD6-Docked ATP7B (PDB: 7XUK)

The structural descriptors used in this repository are extracted from trajectories generated from these two experimental states.

## Feature Set
The models are trained using structural descriptors relevant to the ATP7B copper-binding region, including:
*   Sulfur–sulfur distances
*   Cα distances between key residues
*   Coordination geometry descriptors
*   Backbone dihedral angles (φ and ψ)
*   Methionine side-chain χ angles

**Example Features:**
`M729_C983_dist`, `C983_C985_dist`, `M729_C985_dist`, `Pro984_phi`, `Pro984_psi`, `M729_chi1`, `M1359_chi2`

## Methodology Comparison

| Method | Nonlinear | Probabilistic | MD Application |
|---|:---:|:---:|---|
| **PCA** | No | No | Linear baseline dimensionality reduction |
| **Autoencoder** | Yes | No | Nonlinear feature compression |
| **Variational Autoencoder**| Yes | Yes | Continuous latent feature representation |

## Latent Space Visualization
![Latent Space Comparison](figures/latent_comparisons.png)

**Figure 1.** Comparison of two-dimensional latent representations learned by PCA, Autoencoder, and Variational Autoencoder from identical ATP7B molecular dynamics feature vectors. The Autoencoder captures nonlinear relationships between structural descriptors, whereas the Variational Autoencoder learns a smooth probabilistic latent space suitable for interpolation within the learned feature distribution.

## Evaluation Metrics

| Method | Validation MSE |
|---|---|
| **PCA** | 0.6379 |
| **Autoencoder** | 0.5523 |
| **Variational Autoencoder** | 0.5270 |

## Scientific Notes
The VAE is trained on molecular dynamics-derived structural feature vectors rather than atomic Cartesian coordinates. Consequently, latent-space interpolation represents smooth transitions within the learned feature space and should not be interpreted as generating physically valid 3D protein conformations. 

## Generated Outputs
Executing this workflow produces:
*   Trained Autoencoder and VAE model weights (`.pt` format)
*   Comparative latent-space visualization
*   Training history plots (Loss vs. Epochs)
*   Quantitative reconstruction error comparison

## Repository Structure
```text
md-latent-space-learning/
├── data/
│   └── sample_dataset.csv
├── figures/
│   ├── latent_comparisons.png
│   ├── ae_loss.png
│   └── vae_loss.png
├── models/
│   ├── ae_model.pt
│   └── vae_model.pt
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── run_pipeline.py
├── requirements.txt
└── README.md

## Setup and Reproduction

To reproduce this analysis locally:

```bash
git clone https://github.com/skhasibo/md-latent-space-learning.git
cd md-latent-space-learning

pip install -r requirements.txt

python run_pipeline.py
```

## Future Directions

Potential methodological extensions include:

- Time-lagged Autoencoders and tICA-guided latent learning for capturing slow conformational dynamics.
- Integration with molecular dynamics trajectory representations beyond engineered structural features.
- Diffusion-based generative models for molecular conformational sampling.

