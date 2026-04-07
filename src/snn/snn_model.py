"""
Complete SNN model integrating LIF, STDP, and training loop with all fixes.
"""

import torch
import torch.nn as nn
import numpy as np
from src.snn.lif_neuron import LIFNeuron
from src.snn.stdp_rule import STDPRule
from configs.config import config

class SNNModel(nn.Module):
    """
    Spiking Neural Network with:
    - LIF neurons with refractory period and top-k competition
    - STDP with reduced learning rates and weight normalization
    - Debug logging
    """
    
    def __init__(self, input_size=None, hidden_size=None, output_size=None, time_steps=None):
        super(SNNModel, self).__init__()
        
        # Use provided parameters or fall back to config
        self.input_size = input_size or config.INPUT_SIZE
        self.hidden_size = hidden_size or config.HIDDEN_SIZE
        self.output_size = output_size or config.OUTPUT_SIZE
        self.time_steps = time_steps or config.TIME_STEPS
        
        # Input to Hidden layer
        self.lif_hidden = LIFNeuron(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            time_steps=self.time_steps
        )
        
        # STDP rule
        self.stdp = STDPRule()
        
        # Hidden to Output layer (readout)
        self.readout = nn.Linear(self.hidden_size, self.output_size, bias=False)
        
        # Initialize readout with small random weights
        nn.init.uniform_(self.readout.weight, 0.0, 0.1)
        
        # Tracking
        self.train_step = 0
        
    def reset_states(self):
        """Reset neuron states for new epoch."""
        self.lif_hidden.reset_states()
        
    def forward(self, x, train=True):
        """
        Forward pass through network.
        
        Args:
            x: Input spikes (batch, time, input_size) or (time, input_size)
            train: Whether to apply STDP updates
            
        Returns:
            output: Class predictions (batch, output_size) or (output_size,)
            hidden_spikes: Hidden layer spikes for analysis
        """
        # Store original shape info for output
        input_was_2d = (x.dim() == 2)
        
        # Hidden layer with LIF dynamics
        hidden_spikes, v_trace = self.lif_hidden(x, train=train)
        
        # Apply STDP if training
        if train:
            # STDP handles dimension mismatch internally now
            delta_w = self.stdp(x, hidden_spikes, self.lif_hidden.weight)
            
            # Update weights with normalization
            self.stdp.update_weights(self.lif_hidden.weight, delta_w)
            
            # Additional weight normalization
            self.lif_hidden.apply_weight_normalization()
            
            self.train_step += 1
        
        # Readout layer (rate coding: sum spikes over time)
        spike_counts = hidden_spikes.sum(dim=1)  # (batch, hidden_size) or (hidden_size,)
        
        # Handle output dimension
        if spike_counts.dim() == 1:
            spike_counts = spike_counts.unsqueeze(0)  # (1, hidden_size)
        
        output = self.readout(spike_counts)
        
        # Return matching dimensions to input
        if input_was_2d and output.shape[0] == 1:
            output = output.squeeze(0)  # (output_size,)
            hidden_spikes = hidden_spikes.squeeze(0)  # (time, hidden_size)
        
        return output, hidden_spikes
    
    def get_diagnostics(self):
        """Return comprehensive diagnostic information."""
        return {
            'weight_stats': {
                'mean': self.lif_hidden.weight.mean().item(),
                'std': self.lif_hidden.weight.std().item(),
                'min': self.lif_hidden.weight.min().item(),
                'max': self.lif_hidden.weight.max().item(),
            },
            'spike_history': self.lif_hidden.spike_history,
            'train_steps': self.train_step
        }