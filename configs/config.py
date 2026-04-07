"""System configuration and hyperparameters for neuromorphic emotion detection."""

import numpy as np

class Config:
    # Data parameters
    INPUT_FEATURES = 32  # EEG channels from 10-20 system
    TIME_STEPS = 100     # Temporal resolution for spike trains
    SAMPLING_RATE = 128  # Hz (standard EEG)
    
    # SNN Architecture
    INPUT_SIZE = 32
    HIDDEN_SIZE = 64     # Expand for feature extraction
    OUTPUT_SIZE = 4      # 4 emotion classes (Happy, Sad, Angry, Neutral)
    
    # LIF Neuron parameters
    TAU_MEM = 20.0       # Membrane time constant (ms)
    TAU_SYN = 5.0        # Synaptic time constant (ms)
    V_THRESH = 20.0       # Firing threshold (V) - INCREASED for sparsity
    V_RESET = 0.0        # Reset potential (V)
    DT = 1.0             # Time step (ms)
    
    # Refractory period
    TAU_REFRAC = 5.0     # Refractory period (ms)
    
    # Lateral inhibition (NEW)
    LATERAL_INHIBITION = 0.5  # Membrane potential multiplier after spike
    
    # Top-K competition - REDUCED for competition
    TOP_K = 2           # Only top 10 neurons fire per timestep
    
    # Spike encoding density - REDUCED
    SPIKE_ENCODING_PROB = 0.1  # Multiply input values by 0.1
    
    # Input noise (NEW)
    INPUT_NOISE_STD = 0.01  # Gaussian noise standard deviation
    
    # Weight initialization
    W_INIT_MIN = 0.1     # Uniform initialization min
    W_INIT_MAX = 0.3     # Uniform initialization max
    
    # STDP parameters - KEEP UNCHANGED
    STDP_WINDOW = 20     # STDP time window (ms)
    A_PLUS = 0.001       # Long-term potentiation rate - DO NOT CHANGE
    A_MINUS = 0.0012     # Long-term depression rate - DO NOT CHANGE
    TAU_PLUS = 20.0      # Pre-synaptic trace decay
    TAU_MINUS = 20.0     # Post-synaptic trace decay
    W_MAX = 0.5          # Maximum weight
    W_MIN = -0.2         # Minimum weight
    
    # Training
    EPOCHS = 50
    LEARNING_RATE = 0.01
    BATCH_SIZE = 32
    
    # Hardware constraints
    FIXED_POINT_BITS = 16
    FRACTIONAL_BITS = 8
    CLOCK_PERIOD = 10    # ns (100 MHz)
    
    # Paths
    DATA_PATH = "data/raw/features_raw.csv"
    PROCESSED_PATH = "data/processed/normalized_data.csv"
    WEIGHTS_PATH = "src/weights/weights.mem"
    RESULTS_PATH = "results/"
    
    # Debug logging
    DEBUG = False
    LOG_SPIKE_DIST = False  
    LOG_WEIGHT_STATS = False
    LOG_ACTIVE_NEURONS = False

config = Config()