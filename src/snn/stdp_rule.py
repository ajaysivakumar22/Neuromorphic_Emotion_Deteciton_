"""
STDP learning rule with reduced learning rates and weight normalization.
"""

import torch
import torch.nn as nn
import numpy as np
from configs.config import config

class STDPRule(nn.Module):
    """
    Spike-Timing-Dependent Plasticity with:
    - Reduced learning rates (A_plus=0.001, A_minus=0.0012)
    - Weight normalization after update
    - Asymmetric weight bounds
    """
    
    def __init__(self):
        super(STDPRule, self).__init__()
        
        # STDP parameters from config
        self.a_plus = config.A_PLUS        # 0.001
        self.a_minus = config.A_MINUS      # 0.0012
        self.tau_plus = config.TAU_PLUS
        self.tau_minus = config.TAU_MINUS
        self.w_max = config.W_MAX
        self.w_min = config.W_MIN
        
        print(f"[STDP] Initialized with A_plus={self.a_plus}, A_minus={self.a_minus}")
    
    def forward(self, pre_spikes, post_spikes, weights, dt=1.0):
        """
        Apply STDP weight update.
        
        Args:
            pre_spikes: Pre-synaptic spikes (batch, time, pre_size) or (time, pre_size)
            post_spikes: Post-synaptic spikes (batch, time, post_size) or (time, post_size)
            weights: Current weight matrix (pre_size, post_size)
            dt: Time step
            
        Returns:
            delta_w: Weight changes (pre_size, post_size)
        """
        # FIX: Ensure 3D shape (add batch dim if missing)
        if pre_spikes.dim() == 2:
            pre_spikes = pre_spikes.unsqueeze(0)  # (T, N) -> (1, T, N)
        if post_spikes.dim() == 2:
            post_spikes = post_spikes.unsqueeze(0)  # (T, M) -> (1, T, M)
        
        batch_size, time_steps, pre_size = pre_spikes.shape
        _, _, post_size = post_spikes.shape
        
        # Initialize traces
        pre_trace = torch.zeros(batch_size, pre_size, device=weights.device)
        post_trace = torch.zeros(batch_size, post_size, device=weights.device)
        
        # Accumulate weight changes
        delta_w = torch.zeros_like(weights)
        
        for t in range(time_steps):
            # Update traces (exponential decay)
            pre_trace = pre_trace * (1 - dt / self.tau_plus) + pre_spikes[:, t, :]
            post_trace = post_trace * (1 - dt / self.tau_minus) + post_spikes[:, t, :]
            
            # LTP: Pre before Post (causal)
            post_spike_mask = post_spikes[:, t, :].unsqueeze(1)  # (batch, 1, post)
            pre_trace_expanded = pre_trace.unsqueeze(2)  # (batch, pre, 1)
            
            ltp = self.a_plus * pre_trace_expanded * post_spike_mask  # (batch, pre, post)
            
            # LTD: Post before Pre (anti-causal)
            pre_spike_mask = pre_spikes[:, t, :].unsqueeze(2)  # (batch, pre, 1)
            post_trace_expanded = post_trace.unsqueeze(1)  # (batch, 1, post)
            
            ltd = -self.a_minus * post_trace_expanded * pre_spike_mask  # (batch, pre, post)
            
            # Accumulate
            delta_w += (ltp + ltd).sum(dim=0)  # Sum over batch
        
        # Average over batch
        delta_w /= batch_size
        
        return delta_w
    
    def update_weights(self, weights, delta_w):
        """
        Apply weight update with clipping and normalization.
        
        Args:
            weights: Weight parameter (modified in-place)
            delta_w: Computed weight changes
        """
        with torch.no_grad():
            # Apply update
            weights.data += delta_w
            
            # Clip to bounds
            weights.data = torch.clamp(weights.data, self.w_min, self.w_max)
            
            # Weight normalization
            weight_norm = torch.norm(weights.data, p=2, dim=1, keepdim=True)
            weight_norm = torch.clamp(weight_norm, min=1e-8)
            weights.data /= weight_norm
            
            # Debug
            if config.DEBUG:
                change_magnitude = torch.abs(delta_w).mean().item()
                print(f"[STDP] Weight update magnitude: {change_magnitude:.6f}")