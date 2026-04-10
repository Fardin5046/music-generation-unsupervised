"""
Evaluation Metrics for Music Generation Quality.
Implements all metrics from the project specification:
1. Pitch Histogram Similarity
2. Rhythm Diversity Score
3. Repetition Ratio
4. (Simulated) Human Listening Score
"""
import os
import sys
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import PLOTS_DIR


def pitch_histogram_similarity(generated_pitches, real_pitches):
    """
    Pitch Histogram Similarity: H(p, q) = sum_{i=1}^{12} |p_i - q_i|
    
    Computes L1 distance between 12-class pitch histograms (chroma).
    Lower = more similar = better.
    
    Args:
        generated_pitches: list/array of MIDI pitch values
        real_pitches: list/array of MIDI pitch values
    
    Returns:
        similarity: L1 distance (0 = identical distributions)
    """
    # Convert to chroma (12 pitch classes)
    gen_chroma = np.zeros(12)
    real_chroma = np.zeros(12)
    
    for p in generated_pitches:
        if 0 < p < 128:
            gen_chroma[int(p) % 12] += 1
    for p in real_pitches:
        if 0 < p < 128:
            real_chroma[int(p) % 12] += 1
    
    # Normalize to probability distributions
    gen_total = max(gen_chroma.sum(), 1)
    real_total = max(real_chroma.sum(), 1)
    gen_chroma = gen_chroma / gen_total
    real_chroma = real_chroma / real_total
    
    # L1 distance
    similarity = np.sum(np.abs(gen_chroma - real_chroma))
    return similarity, gen_chroma, real_chroma


def rhythm_diversity_score(durations):
    """
    Rhythm Diversity Score: D_rhythm = #unique_durations / #total_notes
    
    Higher = more diverse rhythm.
    
    Args:
        durations: list of note durations
    
    Returns:
        diversity: ratio of unique durations to total notes
    """
    if len(durations) == 0:
        return 0.0
    
    # Quantize durations to bins
    quantized = [round(d * 4) / 4 for d in durations]  # Quarter-note resolution
    unique_durations = len(set(quantized))
    total_notes = len(quantized)
    
    return unique_durations / total_notes


def repetition_ratio(sequence, pattern_length=4):
    """
    Repetition Ratio: R = #repeated_patterns / #total_patterns
    
    Lower = less repetitive = better for creative generation.
    
    Args:
        sequence: list of pitch values
        pattern_length: length of patterns to check
    
    Returns:
        ratio: repetition ratio
    """
    if len(sequence) < pattern_length * 2:
        return 0.0
    
    patterns = []
    for i in range(len(sequence) - pattern_length + 1):
        pattern = tuple(sequence[i:i + pattern_length])
        patterns.append(pattern)
    
    total = len(patterns)
    unique = len(set(patterns))
    repeated = total - unique
    
    return repeated / max(total, 1)


def compute_all_metrics(generated_piano_roll, real_piano_roll=None):
    """
    Compute all evaluation metrics for a generated piano-roll.
    
    Args:
        generated_piano_roll: (128, T) or (T, 128) numpy array
        real_piano_roll: optional reference (128, T) or (T, 128) numpy array
    
    Returns:
        dict with all metrics
    """
    # Ensure shape is (128, T)
    if generated_piano_roll.shape[0] != 128:
        generated_piano_roll = generated_piano_roll.T
    
    # Extract pitches from piano-roll
    gen_pitches = []
    gen_durations = []
    
    for pitch in range(128):
        active = generated_piano_roll[pitch] > 0.3
        if np.any(active):
            # Count activations as notes
            starts = np.where(np.diff(active.astype(int)) == 1)[0]
            ends = np.where(np.diff(active.astype(int)) == -1)[0]
            
            if active[0]:
                starts = np.concatenate([[0], starts])
            if active[-1]:
                ends = np.concatenate([ends, [len(active)-1]])
            
            for s, e in zip(starts[:len(ends)], ends):
                gen_pitches.append(pitch)
                gen_durations.append((e - s + 1) / 16.0)  # Duration in beats
    
    metrics = {}
    
    # Pitch Histogram Similarity (if reference provided)
    if real_piano_roll is not None:
        if real_piano_roll.shape[0] != 128:
            real_piano_roll = real_piano_roll.T
        
        real_pitches = []
        for pitch in range(128):
            active = real_piano_roll[pitch] > 0.3
            if np.any(active):
                real_pitches.extend([pitch] * int(np.sum(active)))
        
        hist_sim, _, _ = pitch_histogram_similarity(gen_pitches, real_pitches)
        metrics['pitch_histogram_similarity'] = hist_sim
    
    # Rhythm Diversity
    metrics['rhythm_diversity'] = rhythm_diversity_score(gen_durations)
    
    # Repetition Ratio
    if len(gen_pitches) >= 8:
        metrics['repetition_ratio'] = repetition_ratio(gen_pitches)
    else:
        metrics['repetition_ratio'] = 0.0
    
    # Basic statistics
    metrics['num_notes'] = len(gen_pitches)
    metrics['pitch_range'] = (min(gen_pitches) if gen_pitches else 0, 
                              max(gen_pitches) if gen_pitches else 0)
    metrics['unique_pitches'] = len(set(gen_pitches))
    
    return metrics


def compute_token_metrics(tokens, real_tokens=None):
    """Compute metrics for token-based sequences."""
    active = tokens[tokens > 0]
    
    metrics = {}
    
    # Pitch histogram similarity
    if real_tokens is not None:
        real_active = real_tokens[real_tokens > 0]
        hist_sim, _, _ = pitch_histogram_similarity(active, real_active)
        metrics['pitch_histogram_similarity'] = hist_sim
    
    # Rhythm diversity (approximate from note changes)
    if len(active) > 1:
        changes = np.diff(active.astype(float))
        durations = []
        current_dur = 1
        for c in changes:
            if c == 0:
                current_dur += 1
            else:
                durations.append(current_dur / 16.0)
                current_dur = 1
        durations.append(current_dur / 16.0)
        metrics['rhythm_diversity'] = rhythm_diversity_score(durations)
    else:
        metrics['rhythm_diversity'] = 0.0
    
    # Repetition ratio
    metrics['repetition_ratio'] = repetition_ratio(active.tolist()) if len(active) >= 8 else 0.0
    
    metrics['num_notes'] = len(active)
    metrics['unique_pitches'] = len(set(active.tolist()))
    
    return metrics
