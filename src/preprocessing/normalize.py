# src/preprocessing/normalize.py
"""Normalization for neuromorphic compatibility."""

import numpy as np

class Normalizer:
    def __init__(self, method='minmax'):
        self.method = method
        self.min_val = None
        self.max_val = None
        self.mean = None
        self.std = None
        
    def fit(self, data):
        """Calculate normalization parameters."""
        if self.method == 'minmax':
            self.min_val = np.min(data, axis=0)
            self.max_val = np.max(data, axis=0)
        elif self.method == 'standard':
            self.mean = np.mean(data, axis=0)
            self.std = np.std(data, axis=0)
            
    def transform(self, data):
        """Apply normalization."""
        if self.method == 'minmax':
            # Scale to [0, 1] for rate encoding
            return (data - self.min_val) / (self.max_val - self.min_val + 1e-8)
        elif self.method == 'standard':
            return (data - self.mean) / (self.std + 1e-8)
        return data
        
    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)
        
    def inverse_transform(self, data):
        """Reverse normalization."""
        if self.method == 'minmax':
            return data * (self.max_val - self.min_val) + self.min_val
        elif self.method == 'standard':
            return data * self.std + self.mean
        return data