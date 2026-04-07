# src/snn/train_snn.py
"""Training pipeline for SNN with hybrid learning."""

import numpy as np
from tqdm import tqdm
from .snn_model import SNNModel
from configs.config import config

class SNNTrainer:
    def __init__(self, model=None):
        self.model = model if model else SNNModel()
        self.accuracy_history = []
        self.loss_history = []
        
    def train_unsupervised(self, spike_data, epochs=config.EPOCHS):
        """
        Unsupervised STDP training on hidden layer.
        
        Args:
            spike_data: (n_samples, time_steps, input_features)
        """
        print("Starting unsupervised STDP training...")
        
        for epoch in range(epochs):
            total_spikes = 0
            
            for i in tqdm(range(len(spike_data)), desc=f"Epoch {epoch+1}"):
                self.model.reset_states()
                output_spikes, hidden_spikes = self.model.forward(spike_data[i], train=True)
                total_spikes += hidden_spikes.sum()
                
            avg_spikes = total_spikes / len(spike_data)
            print(f"Epoch {epoch+1}: Avg hidden spikes = {avg_spikes:.2f}")
            
    def train_supervised(self, spike_data, labels, epochs=20, lr=config.LEARNING_RATE):
        """
        Supervised training for output layer using spike count error.
        
        Args:
            spike_data: (n_samples, time_steps, input_features)
            labels: (n_samples,) integer class labels
        """
        print("Starting supervised output training...")
        n_samples = len(spike_data)
        
        for epoch in range(epochs):
            correct = 0
            total_loss = 0
            
            for i in tqdm(range(n_samples), desc=f"Supervised Epoch {epoch+1}"):
                self.model.reset_states()
                output_spikes, _ = self.model.forward(spike_data[i], train=False)
                
                # Spike count classification
                spike_counts = output_spikes.sum(axis=0)
                prediction = np.argmax(spike_counts)
                
                # One-hot target
                target = np.zeros(config.OUTPUT_SIZE)
                target[labels[i]] = 1
                
                # Normalize spike counts to probabilities
                if spike_counts.sum() > 0:
                    probs = spike_counts / spike_counts.sum()
                else:
                    probs = np.ones(config.OUTPUT_SIZE) / config.OUTPUT_SIZE
                
                # Cross-entropy loss approximation
                loss = -np.sum(target * np.log(probs + 1e-8))
                total_loss += loss
                
                if prediction == labels[i]:
                    correct += 1
                
                # Update output weights (reward-based)
                # Strengthen weights to correct class, weaken others
                error = target - probs
                
                # Get average hidden activity
                hidden_activity = np.array(self.model.hidden_spike_history[-1])
                if hidden_activity.sum() > 0:
                    hidden_activity = hidden_activity / hidden_activity.sum()
                
                # Weight update (outer product)
                dw = lr * np.outer(error, hidden_activity)
                self.model.w_hidden_output += dw
                self.model.w_hidden_output = np.clip(
                    self.model.w_hidden_output, config.W_MIN, config.W_MAX
                )
            
            accuracy = correct / n_samples
            avg_loss = total_loss / n_samples
            self.accuracy_history.append(accuracy)
            self.loss_history.append(avg_loss)
            
            print(f"Epoch {epoch+1}: Accuracy = {accuracy:.4f}, Loss = {avg_loss:.4f}")
            
    def evaluate(self, spike_data, labels):
        """Evaluate model performance."""
        predictions = []
        
        for i in range(len(spike_data)):
            self.model.reset_states()
            output_spikes, _ = self.model.forward(spike_data[i], train=False)
            spike_counts = output_spikes.sum(axis=0)
            pred = np.argmax(spike_counts)
            predictions.append(pred)
            
        predictions = np.array(predictions)
        accuracy = np.mean(predictions == labels)
        
        return accuracy, predictions