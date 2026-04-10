"""
Rhythm Score Analysis.
Evaluates rhythm diversity and temporal characteristics of generated music.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import PLOTS_DIR


def analyze_rhythm(piano_roll, fs=16):
    """
    Analyze rhythmic properties of a piano-roll.
    
    Args:
        piano_roll: (128, T) numpy array
        fs: time steps per beat
    
    Returns:
        dict of rhythm metrics
    """
    if piano_roll.shape[0] != 128:
        piano_roll = piano_roll.T
    
    # Note onset detection
    note_activity = np.any(piano_roll > 0.3, axis=0).astype(float)
    
    # Inter-onset intervals
    onsets = np.where(np.diff(note_activity) == 1)[0]
    if len(onsets) > 1:
        ioi = np.diff(onsets)
        ioi_beats = ioi / fs
    else:
        ioi_beats = np.array([1.0])
    
    # Note durations
    durations = []
    for pitch in range(128):
        active = piano_roll[pitch] > 0.3
        changes = np.diff(active.astype(int))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]
        if active[0]:
            starts = np.concatenate([[0], starts])
        if active[-1] and len(active) > 0:
            ends = np.concatenate([ends, [len(active)-1]])
        for s, e in zip(starts[:len(ends)], ends):
            durations.append((e - s + 1) / fs)
    
    metrics = {
        'num_onsets': len(onsets),
        'avg_ioi': float(np.mean(ioi_beats)) if len(ioi_beats) > 0 else 0,
        'std_ioi': float(np.std(ioi_beats)) if len(ioi_beats) > 0 else 0,
        'unique_durations': len(set([round(d*4)/4 for d in durations])),
        'total_notes': len(durations),
        'avg_duration': float(np.mean(durations)) if durations else 0,
        'note_density': float(np.mean(note_activity)),
    }
    
    if len(durations) > 0:
        metrics['rhythm_diversity'] = metrics['unique_durations'] / metrics['total_notes']
    else:
        metrics['rhythm_diversity'] = 0.0
    
    return metrics


def plot_rhythm_comparison(model_rhythms, labels, save_name="rhythm_comparison.png"):
    """
    Plot rhythm diversity comparison across models.
    
    Args:
        model_rhythms: list of rhythm metric dicts
        labels: model names
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#FF9800', '#9C27B0', '#00BCD4']
    
    # Rhythm diversity
    diversities = [r.get('rhythm_diversity', 0) for r in model_rhythms]
    axes[0].bar(labels, diversities, color=colors[:len(labels)], edgecolor='black')
    axes[0].set_title('Rhythm Diversity Score', fontsize=13)
    axes[0].set_ylabel('D_rhythm')
    axes[0].grid(True, alpha=0.3, axis='y')
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=30, ha='right')
    
    # Note density
    densities = [r.get('note_density', 0) for r in model_rhythms]
    axes[1].bar(labels, densities, color=colors[:len(labels)], edgecolor='black')
    axes[1].set_title('Note Density', fontsize=13)
    axes[1].set_ylabel('Proportion Active')
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=30, ha='right')
    
    # Average duration
    avg_durs = [r.get('avg_duration', 0) for r in model_rhythms]
    axes[2].bar(labels, avg_durs, color=colors[:len(labels)], edgecolor='black')
    axes[2].set_title('Average Note Duration', fontsize=13)
    axes[2].set_ylabel('Beats')
    axes[2].grid(True, alpha=0.3, axis='y')
    plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=30, ha='right')
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, save_name)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Rhythm comparison saved to {save_path}")
    return save_path
