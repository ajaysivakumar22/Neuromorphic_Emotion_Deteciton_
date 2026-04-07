# src/preprocessing/clean_data.py
"""Data cleaning and validation."""

import numpy as np
import pandas as pd
from scipy import stats

class DataCleaner:
    def __init__(self, data, labels=None):
        self.data = data
        self.labels = labels
        self.logger = self._setup_logger()
        
    def _setup_logger(self):
        import logging
        return logging.getLogger(__name__)
        
    def remove_duplicates(self):
        """Remove duplicate samples."""
        original_len = len(self.data)
        unique_indices = np.unique(self.data, axis=0, return_index=True)[1]
        self.data = self.data[unique_indices]
        if self.labels is not None:
            self.labels = self.labels[unique_indices]
        self.logger.info(f"Removed {original_len - len(self.data)} duplicates")
        return self
        
    def handle_missing(self, strategy='median'):
        """Handle missing values."""
        if np.isnan(self.data).any():
            if strategy == 'median':
                median_vals = np.nanmedian(self.data, axis=0)
                inds = np.where(np.isnan(self.data))
                self.data[inds] = np.take(median_vals, inds[1])
            elif strategy == 'interpolate':
                self.data = pd.DataFrame(self.data).interpolate().values
            self.logger.info("Handled missing values using %s", strategy)
        return self
        
    def remove_outliers(self, threshold=3):
        """Remove statistical outliers using z-score."""
        z_scores = np.abs(stats.zscore(self.data))
        mask = (z_scores < threshold).all(axis=1)
        self.data = self.data[mask]
        if self.labels is not None:
            self.labels = self.labels[mask]
        self.logger.info(f"Removed {(~mask).sum()} outliers")
        return self
        
    def get_clean_data(self):
        return self.data, self.labels