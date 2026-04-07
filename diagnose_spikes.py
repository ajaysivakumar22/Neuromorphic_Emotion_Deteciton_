import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.load_data import DataLoader
from encoding.spike_encoding import RateEncoder

print("=" * 60)
print("SPIKE ENCODING DIAGNOSTICS")
print("=" * 60)

print("\n[1] Loading data...")
try:
    loader = DataLoader('data/raw/features_raw.csv')
    data, labels = loader.load()
    print(f"    Raw data shape: {data.shape}")
    print(f"    Labels: {np.unique(labels)}, distribution: {np.bincount(labels)}")
except Exception as e:
    print(f"    ERROR: {e}")
    sys.exit(1)

print("\n[2] Encoding to spikes...")
try:
    encoder = RateEncoder(time_steps=100, max_rate=100)
    spike_trains = encoder.encode(data)
    print(f"    Spike train shape: {spike_trains.shape}")
except Exception as e:
    print(f"    ERROR: {e}")
    sys.exit(1)

print("\n[3] CRITICAL SPIKE STATISTICS")
firing_rates = np.mean(spike_trains, axis=(0, 1))
global_rate = np.mean(spike_trains)

print(f"    Global firing rate: {global_rate:.4f}")
print(f"    Target range: 0.10 - 0.30")
if global_rate > 0.5:
    print("    [CRITICAL] TOO DENSE! Reduce max_rate or add scaling")
elif global_rate < 0.05:
    print("    [CRITICAL] TOO SPARSE! Increase max_rate")
else:
    print("    [OK] Spike density in reasonable range")

print(f"\n    Per-neuron firing rate stats:")
print(f"      Mean: {np.mean(firing_rates):.4f}")
print(f"      Std:  {np.std(firing_rates):.4f}")
print(f"      Min:  {np.min(firing_rates):.4f}")
print(f"      Max:  {np.max(firing_rates):.4f}")

dead_neurons = np.sum(firing_rates == 0)
saturated_neurons = np.sum(firing_rates > 0.9)
print(f"\n    Dead neurons: {dead_neurons}/{len(firing_rates)}")
print(f"    Saturated neurons: {saturated_neurons}/{len(firing_rates)}")

if dead_neurons > len(firing_rates) * 0.1:
    print("    [WARNING] >10% dead neurons!")
if saturated_neurons > len(firing_rates) * 0.1:
    print("    [WARNING] >10% saturated neurons!")

print("\n[4] SAMPLE VARIATION CHECK")
sample_rates = [np.mean(s) for s in spike_trains]
print(f"    Across samples: mean={np.mean(sample_rates):.4f}, std={np.std(sample_rates):.4f}")

if np.std(sample_rates) < 0.01:
    print("    [WARNING] All samples have identical rates!")

print("\n[5] Generating plots...")
os.makedirs('results/plots', exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].hist(firing_rates, bins=50, edgecolor='black', color='steelblue')
axes[0, 0].axvline(global_rate, color='r', linestyle='--', linewidth=2, label=f'Mean: {global_rate:.3f}')
axes[0, 0].axvline(0.1, color='g', linestyle=':', label='Target (0.1-0.3)')
axes[0, 0].axvline(0.3, color='g', linestyle=':')
axes[0, 0].set_xlabel('Firing Rate')
axes[0, 0].set_ylabel('Neuron Count')
axes[0, 0].set_title('Per-Neuron Firing Rate Distribution')
axes[0, 0].legend()

axes[0, 1].imshow(spike_trains[0][:100, :50].T, aspect='auto', cmap='Greys', interpolation='nearest')
axes[0, 1].set_xlabel('Time Step')
axes[0, 1].set_ylabel('Neuron Index')
axes[0, 1].set_title('Spike Raster (Sample 0, First 50 Neurons)')

spikes_per_timestep = np.sum(spike_trains[0], axis=1)
axes[1, 0].plot(spikes_per_timestep[:200], color='darkblue')
axes[1, 0].set_xlabel('Time Step')
axes[1, 0].set_ylabel('Spike Count')
axes[1, 0].set_title('Spikes per Timestep (First 200 steps)')

axes[1, 1].bar(range(min(20, len(sample_rates))), sample_rates[:20], color='coral')
axes[1, 1].axhline(global_rate, color='black', linestyle='--', label='Global mean')
axes[1, 1].set_xlabel('Sample Index')
axes[1, 1].set_ylabel('Firing Rate')
axes[1, 1].set_title('Firing Rate Across First 20 Samples')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('results/plots/spike_diagnostics.png', dpi=150)
print("    Saved: results/plots/spike_diagnostics.png")

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)

print("\n[VERDICT]")
if global_rate > 0.5:
    print("CRITICAL: Spike density too high! This causes 6400 constant spikes.")
    print("FIX: In RateEncoder.encode(), multiply spike_prob by 0.2")
elif global_rate < 0.05:
    print("CRITICAL: Spike density too low!")
    print("FIX: Increase max_rate or remove scaling")
else:
    print("Spike encoding OK. Check STDP next.")