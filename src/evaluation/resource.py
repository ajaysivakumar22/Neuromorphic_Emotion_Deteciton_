# src/evaluation/resource.py
"""Hardware resource utilization estimation."""

from configs.config import config

class ResourceEvaluator:
    def __init__(self, model):
        self.model = model
        
    def estimate_utilization(self):
        """
        Estimate FPGA/ASIC resource usage.
        
        Returns:
            dict: Resource counts
        """
        # Neurons
        n_lif_hidden = config.HIDDEN_SIZE
        n_lif_output = config.OUTPUT_SIZE
        
        # Synapses (weights)
        n_synapses = (config.INPUT_SIZE * config.HIDDEN_SIZE + 
                     config.HIDDEN_SIZE * config.OUTPUT_SIZE)
        
        # Memory for weights (bits)
        weight_mem_bits = n_synapses * config.FIXED_POINT_BITS
        
        # For FPGA (LUTs, FFs, DSPs, BRAM)
        # Rough estimates based on standard implementations
        luts_per_neuron = 50
        ffs_per_neuron = 32
        dsp_per_neuron = 0  # No multiplication if using lookup tables
        
        luts_per_synapse = 2  # Routing + register
        bram_per_kb = 1
        
        total_luts = (n_lif_hidden + n_lif_output) * luts_per_neuron + \
                     n_synapses * luts_per_synapse
        total_ffs = (n_lif_hidden + n_lif_output) * ffs_per_neuron
        
        # BRAM for weights (36Kb blocks)
        weight_mem_kb = weight_mem_bits / (1024 * 8)
        bram_blocks = int(weight_mem_kb / 36) + 1
        
        return {
            'neurons': {
                'hidden': n_lif_hidden,
                'output': n_lif_output,
                'total': n_lif_hidden + n_lif_output
            },
            'synapses': n_synapses,
            'memory': {
                'bits': weight_mem_bits,
                'kb': weight_mem_kb
            },
            'fpga_estimate': {
                'luts': total_luts,
                'flip_flops': total_ffs,
                'bram_36k': bram_blocks,
                'dsp_slices': 0  # All digital
            },
            'asic_estimate_um2': total_luts * 10  # Rough conversion
        }