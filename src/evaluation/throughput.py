# src/evaluation/throughput.py
"""System throughput analysis."""

from configs.config import config

class ThroughputEvaluator:
    def __init__(self, model):
        self.model = model
        
    def calculate_throughput(self, batch_size=1):
        """
        Calculate samples per second capability.
        
        For neuromorphic: Event-driven = high effective throughput
        """
        # Software simulation throughput (slow)
        time_per_sample_ms = config.TIME_STEPS * 0.1  # Assuming 0.1ms per step Python
        software_tput = 1000 / time_per_sample_ms
        
        # Hardware projected throughput
        # Parallel processing of neurons
        hw_time_per_sample_us = config.TIME_STEPS * (config.CLOCK_PERIOD / 1000)  # us
        hardware_tput = 1e6 / hw_time_per_sample_us  # Samples per second
        
        # With batching (if supported)
        batched_tput = hardware_tput * batch_size
        
        return {
            'software_simulation_hz': software_tput,
            'hardware_projected_hz': hardware_tput,
            'hardware_batched_hz': batched_tput,
            'latency_hidden_us': config.HIDDEN_SIZE * config.CLOCK_PERIOD / 1000,
            'real_time_capable': hardware_tput > config.SAMPLING_RATE
        }