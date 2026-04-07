"""
Enhanced STDP diagnostic script with sparsity and competition.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from src.snn.snn_model import SNNModel
from src.encoding.spike_encoding import encode_spikes
from configs.config import config

def run_diagnostic():
    """Run comprehensive STDP diagnostic with sparsity focus."""
    print("=" * 50)
    print("STDP SPARSITY & COMPETITION DIAGNOSTIC")
    print("=" * 50)
    
    # Initialize model
    model = SNNModel()
    
    # STORE INITIAL WEIGHTS
    initial_weights = model.lif_hidden.weight.detach().clone().numpy()
    
    # Print configuration
    print(f"\nConfiguration (SPARSITY MODE):")
    print(f"  V_THRESH: {config.V_THRESH} (increased for selectivity)")
    print(f"  TOP_K: {config.TOP_K} (strict competition)")
    print(f"  SPIKE_ENCODING_PROB: {config.SPIKE_ENCODING_PROB} (reduced density)")
    print(f"  LATERAL_INHIBITION: {config.LATERAL_INHIBITION}")
    print(f"  INPUT_NOISE_STD: {config.INPUT_NOISE_STD}")
    print(f"  A_PLUS: {config.A_PLUS} (unchanged)")
    print(f"  A_MINUS: {config.A_MINUS} (unchanged)")
    
    # Initial weight stats
    print(f"\nInitial weight stats (w_input_hidden):")
    print(f"  Shape: {initial_weights.shape}")
    print(f"  Mean: {initial_weights.mean():.4f}")
    print(f"  Std:  {initial_weights.std():.4f}")
    print(f"  Min:  {initial_weights.min():.4f}")
    print(f"  Max:  {initial_weights.max():.4f}")
    
    # Generate synthetic input with REDUCED density (Fix #2)
    batch_size = 8
    torch.manual_seed(42)
    
    # Create random input data 0-1
    raw_input = torch.rand(batch_size, config.INPUT_SIZE)
    
    # Encode with reduced spike probability
    x = encode_spikes(raw_input, time_steps=config.TIME_STEPS)
    
    print(f"\nInput: {x.sum().item()} spikes across {batch_size} samples")
    print(f"Spike density: {x.mean().item():.4f} (target: ~0.1)")
    
    # Track metrics over passes
    weight_means = [initial_weights.mean()]
    weight_stds = [initial_weights.std()]
    active_neurons_history = []
    spike_cv_history = []
    total_spikes_history = []
    update_magnitudes = []
    
    # Run multiple forward passes
    n_passes = 5
    prev_weights = initial_weights.copy()
    
    for i in range(n_passes):
        print(f"\n--- Forward Pass {i+1}/{n_passes} ---")
        
        output, hidden_spikes = model(x, train=True)
        
        # Analyze hidden layer response
        total_spikes = hidden_spikes.sum().item()
        
        # Active neurons (unique)
        active_per_neuron = (hidden_spikes.sum(dim=1) > 0).float().sum(dim=0)
        unique_active = (active_per_neuron > 0).sum().item()
        
        # Spike distribution
        spike_per_neuron = hidden_spikes.sum(dim=(0, 1)).cpu().numpy()
        
        # Calculate CV
        if spike_per_neuron.mean() > 0:
            cv = spike_per_neuron.std() / spike_per_neuron.mean()
        else:
            cv = 0
        
        # Store history
        active_neurons_history.append(unique_active)
        spike_cv_history.append(cv)
        total_spikes_history.append(total_spikes)
        
        print(f"Hidden layer response:")
        print(f"  Total spikes: {total_spikes}")
        print(f"  Active neurons: {unique_active}/{config.HIDDEN_SIZE} ({100*unique_active/config.HIDDEN_SIZE:.1f}%)")
        print(f"  Spike density: {hidden_spikes.mean().item():.4f}")
        print(f"  Spike CV: {cv:.2f} (target >0.3 for specialization)")
        
        # Weight stats after update
        w_current = model.lif_hidden.weight.detach().numpy()
        weight_means.append(w_current.mean())
        weight_stds.append(w_current.std())
        
        print(f"Weight stats:")
        print(f"  Mean: {w_current.mean():.4f}")
        print(f"  Std:  {w_current.std():.4f}")
        print(f"  Min:  {w_current.min():.4f}")
        print(f"  Max:  {w_current.max():.4f}")
        
        # Check for saturation
        saturated_high = (w_current >= config.W_MAX * 0.99).sum()
        saturated_low = (w_current <= config.W_MIN * 0.99).sum()
        print(f"Saturated weights: {saturated_high} at max, {saturated_low} at min")
        
        # Spike distribution stats
        max_spikes = spike_per_neuron.max()
        min_spikes = spike_per_neuron.min()
        mean_spikes = spike_per_neuron.mean()
        print(f"Spike distribution: max={max_spikes:.0f}, min={min_spikes:.0f}, mean={mean_spikes:.1f}")
        
        # Calculate update magnitude
        update_mag = np.abs(w_current - prev_weights).mean()
        update_magnitudes.append(update_mag)
        print(f"Weight change from previous pass: {update_mag:.6f}")
        
        prev_weights = w_current.copy()
    
    # Final summary
    print(f"\n{'=' * 50}")
    print("FINAL ASSESSMENT - SPARSITY & COMPETITION")
    print(f"{'=' * 50}")
    
    w_final = model.lif_hidden.weight.detach().numpy()
    
    total_weight_change = np.abs(w_final - initial_weights).mean()
    std_change = w_final.std() - initial_weights.std()
    
    print(f"Initial weight stats: μ={initial_weights.mean():.4f}, σ={initial_weights.std():.4f}")
    print(f"Final weight stats:   μ={w_final.mean():.4f}, σ={w_final.std():.4f}")
    print(f"Total mean absolute weight change: {total_weight_change:.6f}")
    
    # Success criteria for SPARSITY
    success = True
    unique_active_final = active_neurons_history[-1]
    cv_final = spike_cv_history[-1]
    
    # Criterion 1: Sparsity (10-25 active neurons, not 64)
    if unique_active_final < 10:
        print(f"[PASS] Sparse activity ({unique_active_final} neurons)")
    elif unique_active_final > 25:
        print(f"[FAIL] Too many active neurons ({unique_active_final}, target 10-25)")
        success = False
    else:
        print(f"[PASS] Good sparsity ({unique_active_final} neurons, target 10-25)")
    
    # Criterion 2: Specialization (CV > 0.3, not uniform)
    if cv_final > 0.3:
        print(f"[PASS] Neuron specialization (CV={cv_final:.2f} > 0.3)")
    else:
        print(f"[FAIL] No specialization (CV={cv_final:.2f}, target >0.3)")
        success = False
    
    # Criterion 3: Weights changing
    if total_weight_change < 0.001:
        print("[FAIL] Weights not changing")
        success = False
    else:
        print(f"[PASS] Weights changing (Δ={total_weight_change:.6f})")
    
    # Criterion 4: No saturation
    saturated_high = (w_final >= config.W_MAX * 0.99).sum()
    if saturated_high > 0:
        print(f"[WARN] {saturated_high} weights saturated")
    else:
        print("[PASS] No weight saturation")
    
    # Criterion 5: Stable learning
    avg_update = np.mean(update_magnitudes) if update_magnitudes else 0
    if avg_update > 0.1:
        print(f"[WARN] Large updates (avg={avg_update:.6f})")
    else:
        print(f"[PASS] Stable updates (avg={avg_update:.6f})")
    
    # Plot diagnostics
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot 1: Active neurons over time
    axes[0, 0].plot(active_neurons_history, 'b-o', linewidth=2, markersize=6)
    axes[0, 0].axhspan(10, 25, alpha=0.2, color='green', label='Target zone')
    axes[0, 0].set_xlabel('Pass')
    axes[0, 0].set_ylabel('Active Neurons')
    axes[0, 0].set_title('Active Neuron Count (Sparsity)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Spike CV over time
    axes[0, 1].plot(spike_cv_history, 'r-s', linewidth=2, markersize=6)
    axes[0, 1].axhline(y=0.3, color='g', linestyle='--', label='Specialization threshold')
    axes[0, 1].set_xlabel('Pass')
    axes[0, 1].set_ylabel('Spike CV')
    axes[0, 1].set_title('Neuron Specialization (CV)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Total spikes over time
    axes[0, 2].plot(total_spikes_history, 'm-d', linewidth=2, markersize=6)
    axes[0, 2].set_xlabel('Pass')
    axes[0, 2].set_ylabel('Total Spikes')
    axes[0, 2].set_title('Total Activity')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Weight std over time (diversity)
    axes[1, 0].plot(weight_stds, 'g-^', linewidth=2, markersize=6)
    axes[1, 0].set_xlabel('Pass')
    axes[1, 0].set_ylabel('Weight Std')
    axes[1, 0].set_title('Weight Diversity')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Final spike distribution (should be UNEVEN)
    axes[1, 1].bar(range(config.HIDDEN_SIZE), spike_per_neuron, color='coral', alpha=0.7)
    axes[1, 1].axhline(y=spike_per_neuron.mean(), color='b', linestyle='--', linewidth=2, label=f'Mean={spike_per_neuron.mean():.1f}')
    axes[1, 1].set_xlabel('Neuron Index')
    axes[1, 1].set_ylabel('Spike Count')
    axes[1, 1].set_title('Spike Distribution (Should be UNEVEN)')
    axes[1, 1].legend()
    
    # Plot 6: Final weight distribution
    axes[1, 2].hist(w_final.flatten(), bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    axes[1, 2].axvline(x=w_final.mean(), color='r', linestyle='--', linewidth=2, label=f'Mean={w_final.mean():.3f}')
    axes[1, 2].set_xlabel('Weight Value')
    axes[1, 2].set_ylabel('Count')
    axes[1, 2].set_title('Final Weight Distribution')
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.savefig('results/plots/stdp_sparsity_diagnostics.png', dpi=150, bbox_inches='tight')
    print(f"\nSaved: results/plots/stdp_sparsity_diagnostics.png")
    
    # Print summary
    print(f"\n{'=' * 50}")
    print("SUMMARY STATISTICS")
    print(f"{'=' * 50}")
    print(f"Passes completed: {n_passes}")
    print(f"Average active neurons: {np.mean(active_neurons_history):.1f} (target 10-25)")
    print(f"Final spike CV: {cv_final:.2f} (target >0.3)")
    print(f"Weight diversity (std): {initial_weights.std():.4f} -> {w_final.std():.4f}")
    print(f"Average update magnitude: {avg_update:.6f}")
    
    print(f"\n{'=' * 50}")
    print(f"DIAGNOSTIC COMPLETE - {'ALL TESTS PASSED' if success else 'SOME TESTS FAILED'}")
    print(f"{'=' * 50}")
    
    return success

if __name__ == "__main__":
    success = run_diagnostic()
    exit(0 if success else 1)