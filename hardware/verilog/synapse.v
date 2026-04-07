# hardware/verilog/synapse.v
/*
 * Synaptic weight storage and multiplication
 * Time-multiplexed for area efficiency
 */
module synapse #(
    parameter WIDTH = 16,
    parameter FRAC_BITS = 8,
    parameter NUM_SYNAPSES = 32
)(
    input wire clk,
    input wire rst_n,
    input wire [$clog2(NUM_SYNAPSES)-1:0] addr,
    input wire signed [WIDTH-1:0] weight_in,
    input wire write_en,
    input wire spike_in,
    output reg signed [WIDTH-1:0] current_out
);

    // Weight memory (synthesizable as BRAM)
    reg signed [WIDTH-1:0] weights [0:NUM_SYNAPSES-1];
    
    // Read weight
    reg signed [WIDTH-1:0] weight_reg;
    
    always @(posedge clk) begin
        if (write_en) begin
            weights[addr] <= weight_in;
        end
        weight_reg <= weights[addr];
    end
    
    // Multiply spike (0 or 1) by weight
    // If spike is 1, output weight, else 0
    always @(*) begin
        current_out = spike_in ? weight_reg : 0;
    end

endmodule