"""
Unified Music Generation Interface.
Provides a single entry point to generate music from all models.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import GENERATED_MIDI_DIR, OUTPUT_DIR


def generate_from_all_models():
    """Generate music samples from all trained models and baselines."""
    print("\n" + "=" * 60)
    print("GENERATING MUSIC FROM ALL MODELS")
    print("=" * 60)
    
    # 1. Random baseline
    from src.baselines.random_generator import generate_random_samples
    print("\n--- Random Generator ---")
    generate_random_samples(5)
    
    # 2. Markov chain
    from src.baselines.markov_chain import train_and_generate_markov
    print("\n--- Markov Chain ---")
    train_and_generate_markov(5)
    
    # 3. List all generated files
    print("\n" + "=" * 60)
    print("ALL GENERATED MIDI FILES:")
    print("=" * 60)
    
    midi_files = sorted([f for f in os.listdir(GENERATED_MIDI_DIR) if f.endswith('.mid')])
    for f in midi_files:
        size = os.path.getsize(os.path.join(GENERATED_MIDI_DIR, f))
        print(f"  {f} ({size:,} bytes)")
    
    print(f"\nTotal: {len(midi_files)} MIDI files generated")


if __name__ == "__main__":
    generate_from_all_models()
