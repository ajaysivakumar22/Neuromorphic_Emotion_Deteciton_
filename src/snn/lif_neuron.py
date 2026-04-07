"""
Leaky Integrate-and-Fire (LIF) neuron with TRUE sparsity and competition.
"""

import torch
import torch.nn as nn
import numpy as np
from configs.config import config

class LIFNeuron(nn.Module):
    """
    Leaky Integrate-and-Fire neuron model with:
    - Strict top-k=2 (hard limit per timestep)
    - FIXED high threshold (20.0) — only strongest neurons fire
    - Moderate lateral inhibition (0.5)
    - STRONG weight variance (log-normal initialization)
    - Tighter weight clipping (0.02-0.4) to prevent saturation
    - Winner stabilization (+2.0 boost to keep winners winning)
    - Input noise for variability
    """
    
    def __init__(self, input_size, hidden_size, time_steps):
        super(LIFNeuron, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.time_steps = time_steps
        
        # LIF parameters from config
        self.tau_mem = config.TAU_MEM
        self.tau_syn = config.TAU_SYN
        self.v_thresh = 20.0  # EXTREME: Only strongest neurons fire
        self.v_reset = config.V_RESET
        self.dt = config.DT
        self.tau_refrac = config.TAU_REFRAC
        
        # Top-k competition — STRICT LIMIT
        self.top_k = 2  # Only 2 winners per timestep
        
        # Moderate lateral inhibition
        self.lateral_inhibition = 0.5
        
        # Input noise
        self.input_noise_std = config.INPUT_NOISE_STD  # 0.01
        
        # Synaptic weight with STRONG variance (log-normal: few strong, many weak)
        self.weight = nn.Parameter(
            torch.empty(input_size, hidden_size).log_normal_(mean=-2.0, std=1.0)
        )
        # Tighter initial clamp to prevent saturation
        with torch.no_grad():
            self.weight.clamp_(0.02, 0.4)  # Tighter bounds (was 0.01-1.0)
        
        # State variables
        self.reset_states()
        
        # Debug tracking
        self.spike_history = []
        self.voltage_history = []
        
    def reset_states(self):
        """Reset neuron states for new forward pass."""
        self.v_mem = None
        self.i_syn = None
        self.refrac_count = None
        
    def forward(self, x, train=True):
        """
        Forward pass with TRUE sparsity.
        
        Args:
            x: Input spike tensor (batch, time_steps, input_size) or (time_steps, input_size)
            train: Whether in training mode
            
        Returns:
            spikes: Output spikes (batch, time_steps, hidden_size)
            v_mem_trace: Membrane voltage trace for debugging
        """
        # FIX: Handle both 2D (single sample) and 3D (batch) input
        if x.dim() == 2:
            # Single sample: (time_steps, input_size) -> (1, time_steps, input_size)
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Initialize states if needed
        if self.v_mem is None or self.v_mem.shape[0] != batch_size:
            self.v_mem = torch.zeros(batch_size, self.hidden_size, device=x.device)
            self.i_syn = torch.zeros(batch_size, self.hidden_size, device=x.device)
            self.refrac_count = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        # Add noise to input
        if train:
            noise = torch.randn_like(x) * self.input_noise_std
            x = x + noise
        
        # Compute synaptic input
        i_in = torch.matmul(x, self.weight)
        
        spikes = []
        v_mem_trace = []
        
        for t in range(self.time_steps):
            # Update synaptic current
            self.i_syn = self.i_syn * (1 - self.dt / self.tau_syn) + i_in[:, t, :]
            
            # Update membrane potential (only if not in refractory period)
            in_refrac = self.refrac_count > 0
            self.v_mem = torch.where(
                in_refrac,
                self.v_mem * 0.8,
                self.v_mem * (1 - self.dt / self.tau_mem) + self.i_syn * self.dt
            )
            
            # Decrement refractory counter
            self.refrac_count = torch.clamp(self.refrac_count - self.dt, min=0)
            
            # Generate spikes with HARD top-k limit
            spike = self._hard_topk_spikes(self.v_mem)
            
            # WINNER STABILIZATION: Boost winners so they keep winning
            spike_mask = (spike > 0).float()
            if train and spike_mask.sum() > 0:
                # Winners get +2.0 boost (helps them reach threshold again)
                self.v_mem = self.v_mem + spike * 2.0
            
            # Lateral inhibition: suppress non-spiking neurons
            if spike_mask.sum() > 0:
                # Winners reset, losers suppressed
                self.v_mem = torch.where(
                    spike > 0,
                    torch.full_like(self.v_mem, self.v_reset),  # Reset winners
                    self.v_mem * self.lateral_inhibition  # Suppress losers (×0.5)
                )
            
            # Set refractory period for spiking neurons
            self.refrac_count = torch.where(
                spike > 0,
                torch.full_like(self.refrac_count, self.tau_refrac),
                self.refrac_count
            )
            
            spikes.append(spike)
            v_mem_trace.append(self.v_mem.clone())
        
        spikes = torch.stack(spikes, dim=1)
        v_mem_trace = torch.stack(v_mem_trace, dim=1)
        
        # Debug logging
        if config.DEBUG and train:
            self._log_diagnostics(spikes)
        
        return spikes, v_mem_trace
    
    def _hard_topk_spikes(self, voltage):
        """
        HARD top-k: Only exactly k neurons can fire, and only if above threshold.
        
        Args:
            voltage: Membrane potential (batch, hidden_size)
            
        Returns:
            spikes: Binary spike tensor (batch, hidden_size)
        """
        batch_size = voltage.shape[0]
        spikes = torch.zeros_like(voltage)
        
        for b in range(batch_size):
            # Only neurons above threshold can even be considered
            above_thresh = voltage[b] >= self.v_thresh
            
            if above_thresh.sum() == 0:
                continue  # No one fires this timestep
            
            # Get indices and values of neurons above threshold
            above_indices = torch.where(above_thresh)[0]
            above_values = voltage[b][above_indices]
            
            # Sort by voltage (highest first)
            sorted_vals, sorted_local_idx = torch.sort(above_values, descending=True)
            
            # Take exactly top-k or fewer if not enough above threshold
            k_effective = min(self.top_k, above_indices.shape[0])
            
            if k_effective > 0:
                # Get the global indices of the winners
                winner_local_indices = sorted_local_idx[:k_effective]
                winner_global_indices = above_indices[winner_local_indices]
                spikes[b, winner_global_indices] = 1.0
        
        return spikes
    
    def _log_diagnostics(self, spikes):
        """Debug logging with focus on sparsity metrics."""
        batch_size, time_steps, hidden_size = spikes.shape
        
        # Active neuron count (unique neurons that fired at least once)
        active_per_neuron = (spikes.sum(dim=1) > 0).float().sum(dim=0)
        total_active = (active_per_neuron > 0).sum().item()
        
        # Spike distribution per neuron
        spike_counts = spikes.sum(dim=(0, 1)).cpu().numpy()
        
        # Calculate CV (coefficient of variation)
        if spike_counts.mean() > 0:
            cv = spike_counts.std() / spike_counts.mean()
        else:
            cv = 0
        
        # Weight stats
        with torch.no_grad():
            w_mean = self.weight.mean().item()
            w_std = self.weight.std().item()
            w_min = self.weight.min().item()
            w_max = self.weight.max().item()
        
        print(f"\n[DEBUG] LIF Layer Diagnostics:")
        print(f"  Active neurons: {total_active}/{hidden_size} ({100*total_active/hidden_size:.1f}%)")
        print(f"  Total spikes: {spikes.sum().item()}")
        print(f"  Spike density: {spikes.mean().item():.4f}")
        print(f"  Spike CV (specialization): {cv:.2f} (target >0.3)")
        print(f"  Fixed threshold: {self.v_thresh:.2f}")
        print(f"  Top-k: {self.top_k}")
        print(f"  Weight stats: μ={w_mean:.4f}, σ={w_std:.4f}, [{w_min:.4f}, {w_max:.4f}]")
        
        # Store for external access
        self.spike_history.append(spike_counts)
        self.voltage_history.append(self.v_mem.detach().cpu().numpy())
    
    def apply_weight_normalization(self):
        """Normalize weights with tighter bounds to prevent saturation."""
        with torch.no_grad():
            # Hard clip to tight bounds before normalization (PREVENTS SATURATION)
            self.weight.data.clamp_(0.02, 0.4)  # Tighter bounds (was 0.01-1.0)
            
            # L2 normalize
            weight_norm = torch.norm(self.weight, p=2, dim=1, keepdim=True)
            weight_norm = torch.clamp(weight_norm, min=1e-8)
            self.weight.data /= weight_norm
            
            # Scale to lower target mean to prevent runaway growth
            target_mean = 0.15  # Lower mean (was 0.2)
            current_mean = self.weight.mean().item()
            if current_mean > 0:
                self.weight.data *= (target_mean / current_mean)