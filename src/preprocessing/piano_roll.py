"""
Piano Roll Processing: Creates fixed-length windowed piano-roll segments
and handles train/val/test splitting.
"""
import os
import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (SEQUENCE_LENGTH, NUM_PITCHES, PROCESSED_DIR, SPLIT_DIR, 
                         MAESTRO_DIR, MAESTRO_CSV, MAX_FILES)
from src.preprocessing.midi_parser import load_and_process_midi_files, load_maestro_metadata


MAX_WINDOWS_PER_FILE = 30  # Cap windows per file to avoid OOM


def create_piano_roll_windows(piano_roll, window_size=SEQUENCE_LENGTH, stride=None,
                               max_windows=MAX_WINDOWS_PER_FILE):
    """
    Segment a piano-roll into fixed-length windows.
    
    Args:
        piano_roll: numpy array of shape (128, T)
        window_size: length of each window (timesteps)
        stride: step size between windows (default: window_size, no overlap)
        max_windows: maximum windows per file
    
    Returns:
        windows: list of (128, window_size) arrays
    """
    if stride is None:
        stride = window_size  # No overlap to reduce memory
    
    T = piano_roll.shape[1]
    windows = []
    
    for start in range(0, T - window_size, stride):
        window = piano_roll[:, start:start + window_size]
        # Skip mostly-silent windows
        if np.sum(window) > window_size * 0.5:
            windows.append(window)
            if len(windows) >= max_windows:
                break
    
    return windows


def process_all_data(max_files=MAX_FILES):
    """
    Full preprocessing pipeline:
    1. Load MIDI files per split
    2. Convert to piano-roll windows
    3. Save to disk
    
    Returns:
        dict with 'train', 'validation', 'test' numpy arrays
    """
    datasets = {}
    
    for split in ['train', 'validation', 'test']:
        print(f"\n{'='*50}")
        print(f"Processing {split} split...")
        print(f"{'='*50}")
        
        # Determine max files per split (kept small for CPU/memory)
        if split == 'train':
            split_max = min(max_files, 30)
        elif split == 'validation':
            split_max = min(max_files // 5, 10)
        else:
            split_max = min(max_files // 5, 10)
        
        piano_rolls, metadata = load_and_process_midi_files(
            max_files=split_max, split=split
        )
        
        all_windows = []
        for pr in tqdm(piano_rolls, desc=f"Windowing {split}"):
            windows = create_piano_roll_windows(pr)
            all_windows.extend(windows)
        
        if len(all_windows) > 0:
            data = np.array(all_windows, dtype=np.float32)
            # Transpose: (N, 128, seq_len) -> (N, seq_len, 128) for RNN processing
            data = np.transpose(data, (0, 2, 1))
            datasets[split] = data
            
            # Save to disk
            save_path = os.path.join(SPLIT_DIR, f"{split}_piano_roll.npy")
            np.save(save_path, data)
            print(f"  Saved {split}: {data.shape} to {save_path}")
        else:
            print(f"  WARNING: No data for {split} split!")
            datasets[split] = np.array([])
    
    return datasets


def load_processed_data():
    """Load preprocessed piano-roll data from disk."""
    datasets = {}
    for split in ['train', 'validation', 'test']:
        path = os.path.join(SPLIT_DIR, f"{split}_piano_roll.npy")
        if os.path.exists(path):
            datasets[split] = np.load(path)
            print(f"Loaded {split}: {datasets[split].shape}")
        else:
            print(f"WARNING: {path} not found. Run preprocessing first.")
    return datasets


def get_data_statistics(data):
    """Compute basic statistics of the processed data."""
    return {
        'shape': data.shape,
        'mean': float(np.mean(data)),
        'std': float(np.std(data)),
        'min': float(np.min(data)),
        'max': float(np.max(data)),
        'sparsity': float(1.0 - np.count_nonzero(data) / data.size),
        'num_samples': data.shape[0],
        'seq_length': data.shape[1],
        'num_pitches': data.shape[2]
    }


if __name__ == "__main__":
    print("Running full preprocessing pipeline...")
    datasets = process_all_data()
    
    for split, data in datasets.items():
        if len(data) > 0:
            stats = get_data_statistics(data)
            print(f"\n{split} statistics:")
            for k, v in stats.items():
                print(f"  {k}: {v}")
