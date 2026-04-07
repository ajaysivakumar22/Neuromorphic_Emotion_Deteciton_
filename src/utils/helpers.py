# src/utils/helpers.py
"""Utility functions for neuromorphic processing."""

import numpy as np
import logging
import os

def setup_logger(name):
    """Configure logger for production monitoring."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('results/logs/training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)

def ensure_dir(path):
    """Create directory if not exists."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

def fixed_point_convert(float_val, int_bits=8, frac_bits=8):
    """Convert float to fixed-point representation for hardware."""
    scale = 2 ** frac_bits
    max_val = 2 ** (int_bits + frac_bits - 1) - 1
    min_val = -(2 ** (int_bits + frac_bits - 1))
    
    fixed = int(float_val * scale)
    return max(min(fixed, max_val), min_val)

def softmax(x):
    """Stable softmax for classification."""
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum(axis=0)

def confusion_matrix(y_true, y_pred, num_classes):
    """Calculate confusion matrix for evaluation."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm