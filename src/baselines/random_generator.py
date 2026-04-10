"""
Baseline 1: Random Note Generator
Generates completely random note sequences - serves as a naive baseline.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import GENERATED_MIDI_DIR, SEQUENCE_LENGTH, NUM_PITCHES
from src.generation.midi_export import piano_roll_to_midi, tokens_to_midi


def generate_random_piano_roll(seq_length=SEQUENCE_LENGTH, num_pitches=NUM_PITCHES, 
                                density=0.05):
    """
    Generate a random piano-roll.
    Randomly activates notes with given density.
    """
    piano_roll = np.zeros((num_pitches, seq_length), dtype=np.float32)
    
    for t in range(seq_length):
        # Randomly activate pitches
        num_active = max(1, int(np.random.exponential(2)))
        pitches = np.random.randint(36, 84, size=num_active)  # Musical range
        for p in pitches:
            piano_roll[p, t] = 1.0
    
    return piano_roll


def generate_random_tokens(length=200):
    """Generate random pitch tokens."""
    # Random pitches in musical range
    tokens = np.random.randint(36, 84, size=length)
    return tokens


def generate_random_samples(num_samples=5, output_dir=GENERATED_MIDI_DIR):
    """Generate random baseline MIDI files."""
    print("Generating Random Baseline Samples...")
    
    for i in range(num_samples):
        # Piano-roll version
        pr = generate_random_piano_roll()
        midi_path = os.path.join(output_dir, f"random_sample_{i+1}.mid")
        piano_roll_to_midi(pr, midi_path)
        print(f"  Generated: {midi_path}")
    
    return num_samples


if __name__ == "__main__":
    generate_random_samples()
