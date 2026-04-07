# src/weights/export_weights.py
"""Export trained weights to hardware-compatible format."""

import numpy as np
from pathlib import Path
from configs.config import config
from src.utils.helpers import fixed_point_convert, ensure_dir

class WeightExporter:
    def __init__(self, model_weights):
        self.weights = model_weights
        self.int_bits = 8
        self.frac_bits = config.FRACTIONAL_BITS
        
    def to_fixed_point(self, weight_matrix):
        """Convert float weights to fixed-point hex format."""
        vectorized_convert = np.vectorize(
            lambda x: fixed_point_convert(x, self.int_bits, self.frac_bits)
        )
        return vectorized_convert(weight_matrix)
        
    def export_mem(self, filepath=config.WEIGHTS_PATH):
        """
        Export weights to .mem file for Verilog $readmemh.
        Format: @address data (hex)
        """
        ensure_dir(filepath)
        
        w_ih = self.to_fixed_point(self.weights['w_input_hidden'])
        w_ho = self.to_fixed_point(self.weights['w_hidden_output'])
        
        with open(filepath, 'w') as f:
            # Write header
            f.write(f"// SNN Weights for VLSI Implementation\n")
            f.write(f"// Input-Hidden: {w_ih.shape}, Hidden-Output: {w_ho.shape}\n")
            f.write(f"// Format: Q{self.int_bits}.{self.frac_bits}\n\n")
            
            addr = 0
            
            # Input to Hidden weights
            f.write("// Input to Hidden weights\n")
            for i in range(w_ih.shape[0]):
                for j in range(w_ih.shape[1]):
                    # Convert to 16-bit hex
                    val = int(w_ih[i, j]) & 0xFFFF
                    f.write(f"@{addr:04X} {val:04X}\n")
                    addr += 1
                    
            f.write("\n// Hidden to Output weights\n")
            for i in range(w_ho.shape[0]):
                for j in range(w_ho.shape[1]):
                    val = int(w_ho[i, j]) & 0xFFFF
                    f.write(f"@{addr:04X} {val:04X}\n")
                    addr += 1
                    
        print(f"Weights exported to {filepath}")
        return filepath
        
    def export_coe(self, filepath):
        """Export to Xilinx COE format if needed."""
        w_ih = self.to_fixed_point(self.weights['w_input_hidden'])
        
        with open(filepath, 'w') as f:
            f.write("memory_initialization_radix=16;\n")
            f.write("memory_initialization_vector=\n")
            
            values = []
            for i in range(w_ih.shape[0]):
                for j in range(w_ih.shape[1]):
                    val = int(w_ih[i, j]) & 0xFFFF
                    values.append(f"{val:04X}")
                    
            f.write(",\n".join(values) + ";\n")