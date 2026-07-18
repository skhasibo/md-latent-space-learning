"""
Training utilities for Autoencoder (AE) and Variational Autoencoder (VAE).

This module implements model optimization, validation, early stopping,
and model checkpointing. It supports both deterministic (AE) and
probabilistic (VAE) architectures using a unified training workflow.
"""



import copy
import torch
import torch.nn as nn
import torch.optim as optim

def vae_loss_fn(reconstructed, x, mu, logvar):
    MSE = nn.functional.mse_loss(reconstructed, x, reduction='mean')
    KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + 0.01 * KLD

def train_model(model, train_loader, val_loader, is_vae=False, epochs=150, patience=15, lr=0.001, model_path=""):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    train_history, val_history = [], []
    best_loss = float('inf')
    patience_counter = 0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            x_b = batch[0]
            optimizer.zero_grad()
            
            if is_vae:
                mu, logvar, recon = model(x_b)
                loss = vae_loss_fn(recon, x_b, mu, logvar)
            else:
                _, recon = model(x_b)
                loss = criterion(recon, x_b)
                
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x_b.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_history.append(train_loss)
        
        # Validation step
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x_b = batch[0]
                if is_vae:
                    mu, logvar, recon = model(x_b)
                    loss = vae_loss_fn(recon, x_b, mu, logvar)
                else:
                    _, recon = model(x_b)
                    loss = criterion(recon, x_b)
                val_loss += loss.item() * x_b.size(0)
                
        val_loss /= len(val_loader.dataset)
        val_history.append(val_loss)
        
        # Early Stopping check
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f" Early stopping triggered at epoch {epoch+1}")
            break
            
    model.load_state_dict(best_model_wts)
    if model_path:
        torch.save(model.state_dict(), model_path)
        
    return train_history, val_history
