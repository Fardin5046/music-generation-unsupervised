"""
Baseline 2: Markov Chain Music Model
First-order Markov chain trained on pitch transitions from the dataset.
"""
import os
import sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import GENERATED_MIDI_DIR, SPLIT_DIR, NUM_PITCHES, SEQUENCE_LENGTH
from src.generation.midi_export import piano_roll_to_midi, tokens_to_midi


class MarkovChainMusic:
    """
    First-order Markov chain for music generation.
    Learns transition probabilities between pitches from training data.
    """
    
    def __init__(self, num_pitches=NUM_PITCHES):
        self.num_pitches = num_pitches
        self.transition_matrix = np.ones((num_pitches, num_pitches)) * 1e-6  # Laplace smoothing
        self.start_probs = np.ones(num_pitches) * 1e-6
        self.trained = False
    
    def train(self, piano_rolls):
        """
        Learn transition probabilities from piano-roll data.
        
        Args:
            piano_rolls: numpy array of shape (N, seq_len, 128)
        """
        print("Training Markov chain on pitch transitions...")
        
        for sample in piano_rolls:
            # sample: (seq_len, 128) - get active pitch at each timestep
            for t in range(len(sample)):
                active = np.where(sample[t] > 0.3)[0]
                if len(active) > 0:
                    # Track starting notes
                    if t == 0:
                        for p in active:
                            self.start_probs[p] += 1
                    
                    # Track transitions
                    if t > 0:
                        prev_active = np.where(sample[t-1] > 0.3)[0]
                        if len(prev_active) > 0:
                            for prev_p in prev_active:
                                for cur_p in active:
                                    self.transition_matrix[prev_p, cur_p] += 1
        
        # Normalize to probabilities
        row_sums = self.transition_matrix.sum(axis=1, keepdims=True)
        self.transition_matrix = self.transition_matrix / np.maximum(row_sums, 1e-6)
        
        self.start_probs = self.start_probs / max(self.start_probs.sum(), 1e-6)
        
        self.trained = True
        print(f"Markov chain trained. Non-zero transitions: {np.count_nonzero(self.transition_matrix)}")
    
    def generate_sequence(self, length=SEQUENCE_LENGTH):
        """
        Generate a pitch sequence using the trained Markov chain.
        
        Returns:
            piano_roll: (128, length) binary piano-roll
        """
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        piano_roll = np.zeros((self.num_pitches, length), dtype=np.float32)
        
        # Sample starting pitch
        current_pitch = np.random.choice(self.num_pitches, p=self.start_probs)
        piano_roll[current_pitch, 0] = 1.0
        
        for t in range(1, length):
            # Sample next pitch from transition probabilities
            probs = self.transition_matrix[current_pitch]
            probs = probs / probs.sum()  # Ensure normalization
            current_pitch = np.random.choice(self.num_pitches, p=probs)
            piano_roll[current_pitch, t] = 1.0
        
        return piano_roll
    
    def generate_token_sequence(self, length=200):
        """Generate a token sequence."""
        if not self.trained:
            raise ValueError("Model not trained!")
        
        tokens = []
        current = np.random.choice(self.num_pitches, p=self.start_probs)
        tokens.append(current + 1)  # +1 for token offset
        
        for _ in range(length - 1):
            probs = self.transition_matrix[current] / self.transition_matrix[current].sum()
            current = np.random.choice(self.num_pitches, p=probs)
            tokens.append(current + 1)
        
        return np.array(tokens)


def train_and_generate_markov(num_samples=5):
    """Train Markov chain and generate samples."""
    print("=" * 60)
    print("BASELINE: Markov Chain Music Model")
    print("=" * 60)
    
    # Load training data
    train_path = os.path.join(SPLIT_DIR, "train_piano_roll.npy")
    if not os.path.exists(train_path):
        print("ERROR: No training data found. Run preprocessing first.")
        return None
    
    train_data = np.load(train_path)
    print(f"Training data: {train_data.shape}")
    
    # Train Markov chain
    markov = MarkovChainMusic()
    markov.train(train_data)
    
    # Generate samples
    print(f"\nGenerating {num_samples} Markov chain samples...")
    for i in range(num_samples):
        pr = markov.generate_sequence(length=SEQUENCE_LENGTH)
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"markov_sample_{i+1}.mid")
        piano_roll_to_midi(pr, midi_path)
        print(f"  Generated: {midi_path}")
    
    return markov


if __name__ == "__main__":
    train_and_generate_markov()
