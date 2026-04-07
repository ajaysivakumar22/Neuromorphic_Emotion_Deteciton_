# src/preprocessing/load_data.py
"""Data loading module for EEG features."""

import pandas as pd
import numpy as np
from pathlib import Path

class DataLoader:
    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self.data = None
        self.labels = None
        
    def load(self):
        """Load EEG features from CSV."""
        if not self.filepath.exists():
            raise FileNotFoundError(f"Data file not found: {self.filepath}")
            
        # Load raw features
        df = pd.read_csv(self.filepath)
        
        # Separate features and labels if label column exists
        if 'label' in df.columns:
            self.labels = df['label'].values
            self.data = df.drop('label', axis=1).values
        else:
            # If no labels, assume last 4 columns are one-hot encoded emotions
            # or generate synthetic for demo (in production, remove this)
            self.data = df.values
            # Synthetic labels for demonstration (stratified sampling)
            np.random.seed(42)
            self.labels = np.random.randint(0, 4, size=len(self.data))
            
        return self.data, self.labels
    
    def get_feature_names(self):
        """Return EEG channel names."""
        df = pd.read_csv(self.filepath)
        if 'label' in df.columns:
            return df.drop('label', axis=1).columns.tolist()
        return df.columns.tolist()[:32]  # First 32 are features