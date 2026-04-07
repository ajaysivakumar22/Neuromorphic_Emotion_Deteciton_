# hardware/simulation/run.do
# ModelSim/QuestaSim simulation script

# Create working library
vlib work

# Compile Verilog files
vlog ../verilog/lif_neuron.v
vlog ../verilog/synapse.v  
vlog ../verilog/snn_top.v
vlog ../verilog/testbench.v

# Load simulation
vsim -voptargs=+acc tb_snn

# Add waves for debugging
add wave -noupdate /tb_snn/clk
add wave -noupdate /tb_snn/rst_n
add wave -noupdate /tb_snn/start
add wave -noupdate /tb_snn/done
add wave -noupdate -radix binary /tb_snn/spike_in
add wave -noupdate -radix binary /tb_snn/spike_out

# Add internal signals (uncomment for deep debugging)
# add wave -noupdate /tb_snn/dut/hidden_spikes
# add wave -noupdate /tb_snn/dut/output_spikes

# Run simulation
run -all

# Zoom full waveform
wave zoom full

# Save and quit
quit -sim