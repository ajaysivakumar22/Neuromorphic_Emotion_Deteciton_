import numpy as np
import sys
import time
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.load_data import DataLoader
from preprocessing.clean_data import clean_data
from preprocessing.normalize import normalize_data
from encoding.spike_encoding import RateEncoder
from snn.snn_model import SNNModel

print("=" * 60)
print("FULL PIPELINE DEBUG")
print("=" * 60)

print("\n[1] DATA LOADING")
try:
    loader = DataLoader('data/raw/features_raw.csv')
    data, labels = loader.load()
    print(f"    Shape: {data.shape}")
    print(f"    Classes: {np.unique(labels)}")
    print(f"    Distribution: {np.bincount(labels)}")
except Exception as e:
    print(f"    ERROR: {e}")
    sys.exit(1)

print("\n[2] DATA CLEANING")
try:
    data_clean = clean_data(data)
    nan_count = np.isnan(data_clean).sum()
    inf_count = np.isinf(data_clean).sum()
    print(f"    NaN: {nan_count}, Inf: {inf_count}")
except Exception as e:
    print(f"    ERROR: {e}")

print("\n[3] NORMALIZATION")
try:
    data_norm = normalize_data(data_clean)
    print(f"    Means range: [{np.min(np.mean(data_norm, axis=0)):.3f}, {np.max(np.mean(data_norm, axis=0)):.3f}]")
    print(f"    Stds range:  [{np.min(np.std(data_norm, axis=0)):.3f}, {np.max(np.std(data_norm, axis=0)):.3f}]")
except Exception as e:
    print(f"    ERROR: {e}")

print("\n[4] SPIKE ENCODING")
try:
    test_size = min(100, len(data_norm))
    encoder = RateEncoder(time_steps=100, max_rate=100)
    spike_data = encoder.encode(data_norm[:test_size])
    print(f"    Shape: {spike_data.shape}")
    print(f"    Global firing rate: {np.mean(spike_data):.4f}")
    
    if np.mean(spike_data) > 0.5:
        print("    [CRITICAL] Spike density too high!")
    elif np.mean(spike_data) < 0.05:
        print("    [CRITICAL] Spike density too low!")
except Exception as e:
    print(f"    ERROR: {e}")

print("\n[5] SNN TEST (100 hidden neurons)")
try:
    snn_test = SNNModel(n_inputs=32, n_hidden=100, n_outputs=4)
    
    for idx in range(min(5, len(spike_data))):
        try:
            hidden, _ = snn_test.forward_stdp(spike_data[idx])
        except AttributeError:
            hidden = snn_test.forward(spike_data[idx])
        
        total = np.sum(hidden)
        active = np.sum(np.any(hidden, axis=0))
        print(f"    Sample {idx}: {total} spikes, {active}/100 active")
except Exception as e:
    print(f"    ERROR: {e}")

print("\n[6] SPEED BENCHMARK (6400 hidden)")
try:
    snn_big = SNNModel(n_inputs=32, n_hidden=6400, n_outputs=4)
    test_sample = spike_data[0]
    
    t0 = time.time()
    try:
        hidden, _ = snn_big.forward_stdp(test_sample)
    except AttributeError:
        hidden = snn_big.forward(test_sample)
    forward_time = time.time() - t0
    print(f"    Forward: {forward_time*1000:.2f} ms")
    
    t0 = time.time()
    for t in range(min(100, len(test_sample))):
        try:
            snn_big.stdp_update(test_sample[t], hidden[t] if t < len(hidden) else np.zeros(6400), t)
        except AttributeError:
            snn_big.update_stdp(test_sample[t], hidden[t] if t < len(hidden) else np.zeros(6400))
    update_time = (time.time() - t0) / 100
    print(f"    STDP update: {update_time*1000:.2f} ms")
    print(f"    Est. epoch time: {update_time * len(test_sample) * 6451 / 60:.1f} min")
except Exception as e:
    print(f"    ERROR: {e}")

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)