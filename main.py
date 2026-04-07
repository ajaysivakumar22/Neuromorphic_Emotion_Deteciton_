# main.py
"""
Neuromorphic EEG Emotion Detection - Main Pipeline
Production-ready execution script
"""

import numpy as np
from pathlib import Path
import json

from configs.config import config
from src.utils.helpers import setup_logger, ensure_dir
from src.preprocessing.load_data import DataLoader
from src.preprocessing.clean_data import DataCleaner
from src.preprocessing.normalize import Normalizer
from src.encoding.spike_encoding import RateEncoder
from src.snn.snn_model import SNNModel
from src.snn.train_snn import SNNTrainer
from src.weights.export_weights import WeightExporter
from src.evaluation.accuracy import AccuracyEvaluator
from src.evaluation.latency import LatencyEvaluator
from src.evaluation.power import PowerEvaluator
from src.evaluation.resource import ResourceEvaluator
from src.evaluation.throughput import ThroughputEvaluator

def main():
    logger = setup_logger("NeuromorphicSNN")
    logger.info("Starting Neuromorphic Emotion Detection Pipeline")
    
    # 1. Data Loading
    logger.info("Loading EEG data...")
    loader = DataLoader(config.DATA_PATH)
    data, labels = loader.load()
    logger.info(f"Loaded {len(data)} samples with {data.shape[1]} features")
    # Add this after loading data (around line 32):
    print(f"Data shape before cleaning: {data.shape}")
    print(f"First row: {data[0]}")
    # In main.py, after loading, add:
    if data.shape[1] > 32:
        data = data[:, -32:]  # Take last 32 columns
        print(f"Trimmed to last 32 features: {data.shape}")
    
    # 2. Preprocessing
    logger.info("Cleaning data...")
    cleaner = DataCleaner(data, labels)
    data, labels = (cleaner.remove_duplicates()
                   .handle_missing(strategy='median')
                   .get_clean_data())
    
    logger.info("Normalizing...")
    normalizer = Normalizer(method='minmax')
    data = normalizer.fit_transform(data)
    
    # Save processed data
    ensure_dir(config.PROCESSED_PATH)
    np.savetxt(config.PROCESSED_PATH, data, delimiter=',')
    
    # 3. Spike Encoding
    logger.info("Encoding to spike trains...")
    encoder = RateEncoder(time_steps=config.TIME_STEPS)
    spike_data = encoder.encode(data)
    
    # Save spike data
    spike_path = "data/spikes/spike_trains.npy"
    ensure_dir(spike_path)
    np.save(spike_path, spike_data)
    
    # 4. Model Initialization
    logger.info("Initializing SNN...")
    model = SNNModel(
        input_size=config.INPUT_SIZE,
        hidden_size=config.HIDDEN_SIZE,
        output_size=config.OUTPUT_SIZE
    )
    
    # 5. Training
    trainer = SNNTrainer(model)
    
    # Unsupervised feature learning
    trainer.train_unsupervised(spike_data[:int(0.8*len(spike_data))], 
                              epochs=config.EPOCHS)
    
    # Supervised classification
    trainer.train_supervised(spike_data[:int(0.8*len(spike_data))],
                            labels[:int(0.8*len(labels))],
                            epochs=20)
    
    # 6. Evaluation
    logger.info("Evaluating...")
    
    # Split test data
    test_spikes = spike_data[int(0.8*len(spike_data)):]
    test_labels = labels[int(0.8*len(labels)):]
    
    # Accuracy
    acc_eval = AccuracyEvaluator(model, encoder)
    acc_metrics = acc_eval.evaluate(test_spikes, test_labels, 
                                   save_path="results/metrics.json")
    logger.info(f"Test Accuracy: {acc_metrics['accuracy']:.4f}")
    
    # Latency
    lat_eval = LatencyEvaluator(model)
    lat_metrics = lat_eval.measure_inference_latency(test_spikes)
    hw_lat = lat_eval.estimate_hardware_latency()
    logger.info(f"Inference Latency: {lat_metrics['mean_ms']:.2f} ms")
    logger.info(f"Estimated HW Latency: {hw_lat['estimated_latency_ms']:.2f} ms")
    
    # Power
    pow_eval = PowerEvaluator(model)
    pow_metrics = pow_eval.estimate_switching_activity(test_spikes)
    logger.info(f"Energy per inference: {pow_metrics['energy_per_inference_pJ']:.2f} pJ")
    
    # Resources
    res_eval = ResourceEvaluator(model)
    res_metrics = res_eval.estimate_utilization()
    logger.info(f"Synapses: {res_metrics['synapses']}, Neurons: {res_metrics['neurons']['total']}")
    
    # Throughput
    tput_eval = ThroughputEvaluator(model)
    tput_metrics = tput_eval.calculate_throughput()
    logger.info(f"Hardware Throughput: {tput_metrics['hardware_projected_hz']:.0f} samples/sec")
    
    # 7. Export for VLSI
    logger.info("Exporting weights for hardware...")
    weights = model.get_weights()
    exporter = WeightExporter(weights)
    exporter.export_mem()
    
    # Save all metrics
    all_metrics = {
        'accuracy': acc_metrics,
        'latency': {**lat_metrics, **hw_lat},
        'power': pow_metrics,
        'resource': res_metrics,
        'throughput': tput_metrics
    }
    
    with open("results/metrics.json", 'w') as f:
        json.dump(all_metrics, f, indent=2)
        
    logger.info("Pipeline completed successfully!")
    logger.info("Results saved to results/ directory")
    logger.info("Hardware files saved to hardware/ directory")

if __name__ == "__main__":
    main()