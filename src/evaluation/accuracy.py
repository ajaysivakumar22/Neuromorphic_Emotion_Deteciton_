# src/evaluation/accuracy.py
"""Classification accuracy metrics."""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import json
from pathlib import Path

class AccuracyEvaluator:
    def __init__(self, model, encoder):
        self.model = model
        self.encoder = encoder
        
    def evaluate(self, spike_data, labels, save_path=None):
        """
        Comprehensive accuracy evaluation.
        
        Returns:
            dict: Metrics including accuracy, per-class precision/recall
        """
        predictions = []
        inference_times = []
        
        import time
        
        for i in range(len(spike_data)):
            start = time.time()
            self.model.reset_states()
            output_spikes, _ = self.model.forward(spike_data[i], train=False)
            
            # Classification by spike count
            counts = output_spikes.sum(axis=0)
            pred = np.argmax(counts)
            predictions.append(pred)
            
            inference_times.append(time.time() - start)
            
        predictions = np.array(predictions)
        accuracy = np.mean(predictions == labels)
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        # Per-class metrics
        report = classification_report(labels, predictions, 
                                     target_names=['Neutral', 'Happy', 'Sad', 'Angry'],
                                     output_dict=True)
        
        metrics = {
            'accuracy': float(accuracy),
            'mean_inference_time_ms': float(np.mean(inference_times) * 1000),
            'confusion_matrix': cm.tolist(),
            'per_class': report
        }
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                json.dump(metrics, f, indent=2)
                
        return metrics