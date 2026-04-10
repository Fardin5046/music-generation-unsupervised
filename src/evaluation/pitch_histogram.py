"""
Pitch Histogram Analysis and Visualization.
Computes and plots 12-class pitch histograms (chroma distributions).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import PLOTS_DIR

CHROMA_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def compute_chroma_histogram(pitches):
    """Compute 12-class chroma histogram from pitch values."""
    chroma = np.zeros(12)
    for p in pitches:
        if 0 < p < 128:
            chroma[int(p) % 12] += 1
    total = max(chroma.sum(), 1)
    return chroma / total


def extract_pitches_from_piano_roll(piano_roll):
    """Extract active pitch values from a piano-roll."""
    if piano_roll.shape[0] != 128:
        piano_roll = piano_roll.T
    pitches = []
    for pitch in range(128):
        count = np.sum(piano_roll[pitch] > 0.3)
        pitches.extend([pitch] * int(count))
    return pitches


def plot_pitch_histogram_comparison(histograms, labels, title="Pitch Histogram Comparison",
                                     save_name="pitch_histogram_comparison.png"):
    """
    Plot multiple pitch histograms side by side for comparison.
    
    Args:
        histograms: list of 12-element arrays
        labels: list of model names
        title: plot title
        save_name: filename to save
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(12)
    width = 0.8 / len(histograms)
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#FF9800', '#9C27B0', '#00BCD4']
    
    for i, (hist, label) in enumerate(zip(histograms, labels)):
        offset = (i - len(histograms)/2 + 0.5) * width
        ax.bar(x + offset, hist, width, label=label, color=colors[i % len(colors)],
               alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Pitch Class', fontsize=12)
    ax.set_ylabel('Proportion', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(CHROMA_NAMES)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, save_name)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Pitch histogram saved to {save_path}")
    return save_path


def plot_single_histogram(chroma, title="Pitch Distribution", save_name="pitch_histogram.png"):
    """Plot a single pitch histogram."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = plt.cm.Set3(np.linspace(0, 1, 12))
    ax.bar(range(12), chroma, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Pitch Class', fontsize=12)
    ax.set_ylabel('Proportion', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(range(12))
    ax.set_xticklabels(CHROMA_NAMES)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, save_name)
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path
