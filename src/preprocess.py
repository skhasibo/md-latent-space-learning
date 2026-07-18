"""
Data preprocessing utilities for molecular dynamics feature analysis.

This module loads the MD-derived structural feature dataset, performs
train-validation splitting, standardizes the input features, and prepares
PyTorch DataLoaders for model training. Standardization is applied using
training data statistics to prevent data leakage during model evaluation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader

def prepare_data(data_path, batch_size=32, test_size=0.2, random_state=42):
    df = pd.read_csv(data_path)
    
    # Isolate features and target label
    X_raw = df.drop(columns=['System_Label']).values
    labels = df['System_Label'].values
    
    # Train-validation split prior to scaling to avoid data leakage
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_raw, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    # Scale inputs
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    
    # Full dataset scaling for final global projections
    X_all_scaled = scaler.fit_transform(X_raw)
    
    # Convert to PyTorch Tensors
    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, X_all_scaled, labels, X_train_scaled, X_val_scaled
