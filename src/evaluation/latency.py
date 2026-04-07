# src/evaluation/latency.py
"""Latency analysis for real-time requirements."""

import numpy as np
import time
from configs.config import config

class LatencyEvaluator:
    def __init__(self, model):
        self.model = model
        
    def measure_inference_latency(self, spike_data, n_runs=100):
        """
        Measure end-to-end inference latency.
        
        Returns:
            dict: Latency statistics in milliseconds
        """
        latencies = []
        
        # Warm-up
        for _ in range(10):
            self.model.reset_states()
            _ = self.model.forward(spike_data[0], train=False)
            
        # Measure
        for _ in range(n_runs):
            idx = np.random.randint(len(spike_data))
            start = time.perf_counter()
            self.model.reset_states()
            _ = self.model.forward(spike_data[idx], train=False)
            end = time.perf_counter()
            
            latencies.append((end - start) * 1000)  # Convert to ms
            
        stats = {
            'mean_ms': float(np.mean(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'p99_ms': float(np.percentile(latencies, 99))
        }
        
        return stats
        
    def estimate_hardware_latency(self):
        """
        Estimate latency for hardware implementation.
        Based on clock cycles and parallel processing.
        """
        # Each time step requires:
        # - Synaptic multiplication: 1 cycle (parallel)
        # - Accumulation: log2(N) cycles
        # - LIF update: 2 cycles
        
        cycles_per_neuron = 1 + int(np.log2(config.INPUT_SIZE)) + 2
        total_cycles = config.TIME_STEPS * cycles_per_neuron
        latency_ns = total_cycles * config.CLOCK_PERIOD
        latency_ms = latency_ns / 1e6
        
        return {
            'estimated_cycles': total_cycles,
            'estimated_latency_ms': latency_ms,
            'throughput_samples_per_sec': 1000 / latency_ms if latency_ms > 0 else 0
        }