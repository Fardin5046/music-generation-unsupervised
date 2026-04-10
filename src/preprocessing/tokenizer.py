"""
Tokenizer: Converts piano-roll or note events into token sequences
for the Transformer model (Task 3).
"""
import os
import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (VOCAB_SIZE, PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, 
                         TOKEN_SEQ_LENGTH, PROCESSED_DIR)


def piano_roll_to_tokens(piano_roll, seq_length=TOKEN_SEQ_LENGTH):
    """
    Convert piano-roll to a simplified token sequence.
    At each timestep, take the highest active pitch (monophonic simplification).
    
    Args:
        piano_roll: numpy array of shape (128, T)
        seq_length: target sequence length
    
    Returns:
        tokens: numpy array of shape (seq_length,) with pitch values (1-128) or 0 for silence
    """
    T = piano_roll.shape[1]
    tokens = []
    
    for t in range(T):
        frame = piano_roll[:, t]
        active_pitches = np.where(frame > 0.3)[0]  # Threshold for active notes
        if len(active_pitches) > 0:
            # Take the highest pitch (melody line)
            tokens.append(int(active_pitches[-1]) + 1)  # +1 to reserve 0 for PAD
        else:
            tokens.append(0)  # Silence / rest
    
    return np.array(tokens, dtype=np.int64)


def create_token_sequences(piano_rolls, seq_length=TOKEN_SEQ_LENGTH):
    """
    Convert list of piano-rolls to fixed-length token sequences with sliding window.
    
    Args:
        piano_rolls: List of piano-roll arrays
        seq_length: Length of each token sequence
    
    Returns:
        all_sequences: numpy array of shape (N, seq_length)
    """
    all_sequences = []
    
    for pr in piano_rolls:
        tokens = piano_roll_to_tokens(pr, seq_length)
        # If tokens exactly match target length, use directly
        if len(tokens) == seq_length:
            if np.count_nonzero(tokens) > seq_length * 0.2:
                all_sequences.append(tokens)
        else:
            # Create sliding windows for longer sequences
            stride = seq_length // 2  # 50% overlap
            for start in range(0, len(tokens) - seq_length + 1, stride):
                seq = tokens[start:start + seq_length]
                # Skip mostly-silent sequences
                if np.count_nonzero(seq) > seq_length * 0.2:
                    all_sequences.append(seq)
    
    if len(all_sequences) == 0:
        return np.array([], dtype=np.int64).reshape(0, seq_length)
    
    return np.array(all_sequences, dtype=np.int64)


def add_special_tokens(sequence):
    """Add BOS and EOS tokens to a sequence."""
    return np.concatenate([[BOS_TOKEN], sequence, [EOS_TOKEN]])


def save_token_data(sequences, filename="token_sequences.npy"):
    """Save tokenized sequences to disk."""
    path = os.path.join(PROCESSED_DIR, filename)
    np.save(path, sequences)
    print(f"Saved {len(sequences)} token sequences to {path}")
    return path


def load_token_data(filename="token_sequences.npy"):
    """Load tokenized sequences from disk."""
    path = os.path.join(PROCESSED_DIR, filename)
    return np.load(path)


if __name__ == "__main__":
    # Quick test
    test_pr = np.random.rand(128, 500).astype(np.float32)
    test_pr[test_pr < 0.95] = 0  # Make it sparse
    tokens = piano_roll_to_tokens(test_pr)
    print(f"Token sequence shape: {tokens.shape}")
    print(f"Non-zero tokens: {np.count_nonzero(tokens)}")
    
    seqs = create_token_sequences([test_pr])
    print(f"Created {len(seqs)} sequences of length {TOKEN_SEQ_LENGTH}")
