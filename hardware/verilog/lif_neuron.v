# hardware/verilog/lif_neuron.v
/* 
 * Leaky Integrate-and-Fire Neuron Module
 * Fixed-point arithmetic for hardware efficiency
 */
module lif_neuron #(
    parameter WIDTH = 16,
    parameter FRAC_BITS = 8,
    parameter THRESHOLD = 16'h0100  // 1.0 in fixed point
)(
    input wire clk,
    input wire rst_n,
    input wire enable,
    input wire signed [WIDTH-1:0] current_in,  // Synaptic current
    output reg spike_out,
    output reg signed [WIDTH-1:0] membrane_pot
);

    // Internal registers
    reg signed [WIDTH-1:0] synaptic_current;
    reg signed [WIDTH-1:0] v_mem;
    
    // Decay constants (approximated as shifts for power-of-2 taus)
    // Alpha = exp(-dt/tau) ~= 0.95 for dt=1ms, tau=20ms
    // In fixed point: multiply by 243/256 ~= 0.949
    localparam signed [WIDTH-1:0] ALPHA = 16'h00F3;  // 0.949
    localparam signed [WIDTH-1:0] BETA = 16'h00CC;   // 0.8 for synapse
    
    // Accumulator for multiplication (wider to prevent overflow)
    reg signed [2*WIDTH-1:0] mult_temp;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_mem <= 0;
            synaptic_current <= 0;
            spike_out <= 0;
        end else if (enable) begin
            // Synaptic current decay + input
            mult_temp = synaptic_current * BETA;
            synaptic_current <= (mult_temp >>> FRAC_BITS) + current_in;
            
            // Membrane potential integration
            mult_temp = v_mem * ALPHA;
            v_mem <= (mult_temp >>> FRAC_BITS) + synaptic_current;
            
            // Threshold check and reset
            if (v_mem >= THRESHOLD) begin
                spike_out <= 1'b1;
                v_mem <= 0;  // Hard reset
            end else begin
                spike_out <= 1'b0;
            end
            
            membrane_pot <= v_mem;
        end
    end

endmodule