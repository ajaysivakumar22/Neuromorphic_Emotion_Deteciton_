# hardware/verilog/snn_top.v
/*
 * Top-level SNN Network
 * Integrates neurons and synapses with controller
 */
module snn_top #(
    parameter WIDTH = 16,
    parameter INPUT_SIZE = 32,
    parameter HIDDEN_SIZE = 64,
    parameter OUTPUT_SIZE = 4,
    parameter TIME_STEPS = 100
)(
    input wire clk,
    input wire rst_n,
    input wire start,
    input wire [INPUT_SIZE-1:0] spike_in,
    output wire [OUTPUT_SIZE-1:0] spike_out,
    output wire done,
    
    // Weight loading interface
    input wire [$clog2(INPUT_SIZE*HIDDEN_SIZE + HIDDEN_SIZE*OUTPUT_SIZE)-1:0] weight_addr,
    input wire signed [WIDTH-1:0] weight_data,
    input wire weight_write_en
);

    // Control signals
    reg [$clog2(TIME_STEPS)-1:0] time_step;
    reg running;
    wire time_up = (time_step == TIME_STEPS-1);
    
    // Hidden layer
    wire [HIDDEN_SIZE-1:0] hidden_spikes;
    wire signed [WIDTH-1:0] hidden_currents [0:HIDDEN_SIZE-1];
    
    // Output layer  
    wire [OUTPUT_SIZE-1:0] output_spikes;
    
    // Controller
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            time_step <= 0;
            running <= 0;
        end else if (start) begin
            running <= 1;
            time_step <= 0;
        end else if (running && !time_up) begin
            time_step <= time_step + 1;
        end else if (time_up) begin
            running <= 0;
        end
    end
    
    assign done = time_up;
    assign spike_out = output_spikes;
    
    // Hidden layer instantiation (generate for parallel processing)
    genvar i;
    generate
        for (i = 0; i < HIDDEN_SIZE; i = i + 1) begin : hidden_neurons
            lif_neuron #(
                .WIDTH(WIDTH),
                .FRAC_BITS(8)
            ) neuron (
                .clk(clk),
                .rst_n(rst_n),
                .enable(running),
                .current_in(/* Sum of synaptic inputs */),
                .spike_out(hidden_spikes[i]),
                .membrane_pot()
            );
        end
    endgenerate
    
    // Output layer
    generate
        for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin : output_neurons
            lif_neuron #(
                .WIDTH(WIDTH),
                .FRAC_BITS(8)
            ) neuron (
                .clk(clk),
                .rst_n(rst_n),
                .enable(running),
                .current_in(/* Weighted sum of hidden */),
                .spike_out(output_spikes[i]),
                .membrane_pot()
            );
        end
    endgenerate

endmodule