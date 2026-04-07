"""
Spike encoding with reduced density for sparsity.
"""

import torch
import numpy as np
from configs.config import config

# Keep the existing RateEncoder if other code uses it
class RateEncoder:
    """
    Rate-based spike encoder with reduced density.
    """
    def __init__(self, time_steps=None, spike_prob_scale=None):
        self.time_steps = time_steps or config.TIME_STEPS
        self.spike_prob_scale = spike_prob_scale or config.SPIKE_ENCODING_PROB
    
    def encode(self, data):
        """
        Encode data to spikes with reduced probability.
        
        Args:
            data: Input data (numpy array or tensor) (batch, features) or (batch, time, features)
            
        Returns:
            spikes: Spike tensor
        """
        return encode_spikes(data, self.time_steps, self.spike_prob_scale)

def encode_spikes(data, time_steps=None, spike_prob_scale=None):
    """
    Convert continuous data to spike trains with reduced density.
    
    Args:
        data: Input data (numpy array or torch tensor) (batch, features) or (batch, time, features)
        time_steps: Number of time steps
        spike_prob_scale: Override for spike probability scale (default: config.SPIKE_ENCODING_PROB)
        
    Returns:
        spikes: Spike tensor
    """
    if time_steps is None:
        time_steps = config.TIME_STEPS
    
    if spike_prob_scale is None:
        spike_prob_scale = config.SPIKE_ENCODING_PROB  # 0.1
    
    # FIX: Convert numpy to torch if needed
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).float()
    
    # Ensure it's a torch tensor
    if not isinstance(data, torch.Tensor):
        data = torch.tensor(data, dtype=torch.float32)
    
    # Scale data to probability
    # Clamp to valid probability range [0, 1]
    spike_prob = torch.clamp(data * spike_prob_scale, 0.0, 1.0)  # Reduced density
    
    # Generate spikes based on probability
    if len(data.shape) == 2:
        # Static data: expand to time dimension
        batch_size, features = data.shape
        # FIX: Use expand instead of unsqueeze on numpy
        spike_prob_expanded = spike_prob.unsqueeze(1).expand(batch_size, time_steps, features)
        spikes = torch.rand(batch_size, time_steps, features) < spike_prob_expanded
        spikes = spikes.float()
    else:
        # Already temporal
        spikes = torch.rand_like(data) < spike_prob
        spikes = spikes.float()
    
    return spikes