"""
MIDI Parser: Loads MIDI files and converts them to piano-roll representation.
Uses pretty_midi library for parsing.
"""
import os
import numpy as np
import pretty_midi
import csv
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (MAESTRO_DIR, MAESTRO_CSV, SAMPLING_RATE, 
                         NUM_PITCHES, MAX_FILES, PROCESSED_DIR)


def load_maestro_metadata(csv_path=MAESTRO_CSV):
    """Load MAESTRO dataset metadata from CSV."""
    entries = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append({
                'composer': row['canonical_composer'],
                'title': row['canonical_title'],
                'split': row['split'],
                'year': row['year'],
                'midi_filename': row['midi_filename'],
                'duration': float(row['duration'])
            })
    return entries


def midi_to_piano_roll(midi_path, fs=SAMPLING_RATE):
    """
    Convert a MIDI file to a piano-roll matrix.
    
    Args:
        midi_path: Path to MIDI file
        fs: Sampling frequency (frames per second)
    
    Returns:
        piano_roll: numpy array of shape (128, T) with values in [0, 1]
    """
    try:
        midi = pretty_midi.PrettyMIDI(midi_path)
        # Get piano roll (128 pitches × T timesteps)
        piano_roll = midi.get_piano_roll(fs=fs)
        # Normalize velocities to [0, 1]
        piano_roll = np.clip(piano_roll / 127.0, 0.0, 1.0)
        return piano_roll.astype(np.float32)
    except Exception as e:
        print(f"  [WARN] Failed to parse {midi_path}: {e}")
        return None


def load_and_process_midi_files(max_files=MAX_FILES, split=None):
    """
    Load MIDI files from MAESTRO dataset and convert to piano-rolls.
    
    Args:
        max_files: Maximum number of files to process
        split: Optional filter by split ('train', 'validation', 'test')
    
    Returns:
        piano_rolls: List of piano-roll arrays
        metadata: Corresponding metadata entries
    """
    entries = load_maestro_metadata()
    
    if split:
        entries = [e for e in entries if e['split'] == split]
    
    # Limit number of files
    entries = entries[:max_files]
    
    piano_rolls = []
    valid_metadata = []
    
    print(f"Processing {len(entries)} MIDI files...")
    for entry in tqdm(entries, desc="Parsing MIDI"):
        midi_path = os.path.join(MAESTRO_DIR, entry['midi_filename'])
        if not os.path.exists(midi_path):
            continue
        
        pr = midi_to_piano_roll(midi_path)
        if pr is not None and pr.shape[1] > 100:  # Skip very short files
            piano_rolls.append(pr)
            valid_metadata.append(entry)
    
    print(f"Successfully processed {len(piano_rolls)} files")
    return piano_rolls, valid_metadata


def extract_note_events(midi_path):
    """
    Extract individual note events from a MIDI file.
    
    Returns:
        List of dicts with keys: pitch, start, end, velocity, duration
    """
    try:
        midi = pretty_midi.PrettyMIDI(midi_path)
        notes = []
        for instrument in midi.instruments:
            if instrument.is_drum:
                continue
            for note in instrument.notes:
                notes.append({
                    'pitch': note.pitch,
                    'start': note.start,
                    'end': note.end,
                    'velocity': note.velocity,
                    'duration': note.end - note.start
                })
        # Sort by start time
        notes.sort(key=lambda x: x['start'])
        return notes
    except Exception as e:
        print(f"  [WARN] Failed to extract notes from {midi_path}: {e}")
        return []


if __name__ == "__main__":
    # Test the parser
    piano_rolls, metadata = load_and_process_midi_files(max_files=5)
    for i, (pr, meta) in enumerate(zip(piano_rolls, metadata)):
        print(f"  [{i}] {meta['composer']} - {meta['title']}: shape={pr.shape}")
