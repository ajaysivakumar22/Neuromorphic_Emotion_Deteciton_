# hardware/verilog/testbench.v
/*
 * Testbench for SNN verification
 */
`timescale 1ns/1ps

module tb_snn;
    parameter WIDTH = 16;
    parameter CLK_PERIOD = 10;
    
    reg clk, rst_n, start;
    reg [31:0] spike_in;
    wire [3:0] spike_out;
    wire done;
    
    // Instantiate DUT
    snn_top #(
        .WIDTH(WIDTH),
        .INPUT_SIZE(32),
        .HIDDEN_SIZE(64),
        .OUTPUT_SIZE(4)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .spike_in(spike_in),
        .spike_out(spike_out),
        .done(done),
        .weight_addr(0),
        .weight_data(0),
        .weight_write_en(0)
    );
    
    // Clock generation
    initial begin
        clk = 0;
        forever #(CLK_PERIOD/2) clk = ~clk;
    end
    
    // Stimulus
    initial begin
        // Reset
        rst_n = 0;
        start = 0;
        spike_in = 0;
        #(CLK_PERIOD*5);
        rst_n = 1;
        
        // Load weights (simplified)
        // ...
        
        // Run inference
        @(posedge clk);
        spike_in = 32'h0000_0001;  // Single spike on first input
        start = 1;
        @(posedge clk);
        start = 0;
        
        // Wait for completion
        wait(done);
        #(CLK_PERIOD*10);
        
        $display("Output spikes: %b", spike_out);
        $finish;
    end
    
    // Waveform dump
    initial begin
        $dumpfile("waveform.vcd");
        $dumpvars(0, tb_snn);
    end

endmodule