"""
Run comprehensive evaluation across all models.
Generates comparison plots, tables, and the summary figure.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.config import (SPLIT_DIR, PLOTS_DIR, OUTPUT_DIR, NUM_PITCHES,
                         GENERATED_MIDI_DIR, VOCAB_SIZE, TOKEN_SEQ_LENGTH)
from src.evaluation.metrics import compute_all_metrics, compute_token_metrics
from src.evaluation.pitch_histogram import (compute_chroma_histogram,
                                            extract_pitches_from_piano_roll,
                                            plot_pitch_histogram_comparison)
from src.evaluation.rhythm_score import analyze_rhythm, plot_rhythm_comparison


def run_evaluation():
    print("=" * 70)
    print("  COMPREHENSIVE EVALUATION")
    print("=" * 70)

    # Load real data for reference
    train_data = np.load(os.path.join(SPLIT_DIR, "train_piano_roll.npy"))
    real_sample = train_data[0]
    real_pitches = extract_pitches_from_piano_roll(real_sample)
    real_chroma = compute_chroma_histogram(real_pitches)
    real_rhythm = analyze_rhythm(real_sample.T)

    all_metrics = {}
    all_chromas = [real_chroma]
    all_labels = ["Real Data"]
    all_rhythms = [real_rhythm]
    rhythm_labels = ["Real Data"]

    # ── Random Baseline ──
    from src.baselines.random_generator import generate_random_piano_roll
    random_pr = generate_random_piano_roll()
    random_metrics = compute_all_metrics(random_pr, real_sample.T)
    random_chroma = compute_chroma_histogram(extract_pitches_from_piano_roll(random_pr))
    random_rhythm = analyze_rhythm(random_pr)
    all_metrics["Random Generator"] = random_metrics
    all_chromas.append(random_chroma)
    all_labels.append("Random")
    all_rhythms.append(random_rhythm)
    rhythm_labels.append("Random")
    print("  Evaluated: Random Generator")

    # ── Markov Baseline ──
    from src.baselines.markov_chain import MarkovChainMusic
    markov = MarkovChainMusic()
    markov.train(train_data[:50])
    markov_pr = markov.generate_sequence()
    markov_metrics = compute_all_metrics(markov_pr, real_sample.T)
    markov_chroma = compute_chroma_histogram(extract_pitches_from_piano_roll(markov_pr))
    markov_rhythm = analyze_rhythm(markov_pr)
    all_metrics["Markov Chain"] = markov_metrics
    all_chromas.append(markov_chroma)
    all_labels.append("Markov")
    all_rhythms.append(markov_rhythm)
    rhythm_labels.append("Markov")
    print("  Evaluated: Markov Chain")

    # ── Autoencoder (Task 1) ──
    from src.models.autoencoder import LSTMAutoencoder
    ae = LSTMAutoencoder(input_dim=NUM_PITCHES, seq_length=train_data.shape[1])
    ae.load_state_dict(torch.load("outputs/autoencoder_model.pt", weights_only=True))
    ae_gen = ae.generate(1).detach().numpy()[0]
    ae_pr = (ae_gen.T > 0.3).astype(np.float32)
    ae_metrics = compute_all_metrics(ae_pr, real_sample.T)
    ae_chroma = compute_chroma_histogram(extract_pitches_from_piano_roll(ae_pr))
    ae_rhythm = analyze_rhythm(ae_pr)
    all_metrics["Task1: Autoencoder"] = ae_metrics
    all_chromas.append(ae_chroma)
    all_labels.append("Autoencoder")
    all_rhythms.append(ae_rhythm)
    rhythm_labels.append("Autoencoder")
    print("  Evaluated: Autoencoder")

    # ── VAE (Task 2) ──
    from src.models.vae import MusicVAE
    vae = MusicVAE(input_dim=NUM_PITCHES, seq_length=train_data.shape[1])
    vae.load_state_dict(torch.load("outputs/vae_model.pt", weights_only=True))
    vae_gen = vae.generate(1).detach().numpy()[0]
    vae_pr = (vae_gen.T > 0.3).astype(np.float32)
    vae_metrics = compute_all_metrics(vae_pr, real_sample.T)
    vae_chroma = compute_chroma_histogram(extract_pitches_from_piano_roll(vae_pr))
    vae_rhythm = analyze_rhythm(vae_pr)
    all_metrics["Task2: VAE"] = vae_metrics
    all_chromas.append(vae_chroma)
    all_labels.append("VAE")
    all_rhythms.append(vae_rhythm)
    rhythm_labels.append("VAE")
    print("  Evaluated: VAE")

    # ── Transformer (Task 3) ──
    from src.models.transformer import MusicTransformer
    tf = MusicTransformer(vocab_size=VOCAB_SIZE, max_seq_len=TOKEN_SEQ_LENGTH)
    tf.load_state_dict(torch.load("outputs/transformer_model.pt", weights_only=True))
    tf.eval()
    start = torch.randint(30, 90, (1, 3))
    gen = tf.generate(start_tokens=start, max_length=200, temperature=0.8, top_k=20)
    tokens = gen[0].detach().numpy()
    tf_metrics = compute_token_metrics(tokens)
    all_metrics["Task3: Transformer"] = tf_metrics
    print("  Evaluated: Transformer")

    # ── RLHF (Task 4) ──
    rlhf = MusicTransformer(vocab_size=VOCAB_SIZE, max_seq_len=TOKEN_SEQ_LENGTH)
    rlhf.load_state_dict(torch.load("outputs/rlhf_model.pt", weights_only=True))
    rlhf.eval()
    start = torch.randint(30, 90, (1, 3))
    gen = rlhf.generate(start_tokens=start, max_length=200, temperature=0.8, top_k=20)
    tokens = gen[0].detach().numpy()
    rlhf_metrics = compute_token_metrics(tokens)
    all_metrics["Task4: RLHF-Tuned"] = rlhf_metrics
    print("  Evaluated: RLHF-Tuned")

    # ── Generate Plots ──
    print("\nGenerating comparison plots...")
    plot_pitch_histogram_comparison(all_chromas, all_labels)
    plot_rhythm_comparison(all_rhythms, rhythm_labels)

    # ── Results Summary Plot ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. AE loss curve
    ax = axes[0, 0]
    ae_loss_path = os.path.join(PLOTS_DIR, "autoencoder_loss_curve.png")
    ax.text(0.5, 0.5, "See autoencoder_loss_curve.png\n& vae_loss_curves.png",
            ha='center', va='center', fontsize=12, transform=ax.transAxes)
    ax.set_title('Training Loss Curves (see separate plots)', fontsize=13)

    # 2. Rhythm diversity bar chart
    ax = axes[0, 1]
    models = list(all_metrics.keys())
    rhythm_divs = [all_metrics[m].get('rhythm_diversity', 0) for m in models]
    colors = ['#FF5722', '#FF9800', '#2196F3', '#4CAF50', '#9C27B0', '#00BCD4']
    bars = ax.bar(range(len(models)), rhythm_divs, color=colors[:len(models)], edgecolor='black')
    ax.set_title('Rhythm Diversity Comparison', fontsize=13)
    ax.set_ylabel('Diversity Score')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.split(': ')[-1] for m in models], rotation=30, ha='right')
    ax.grid(True, alpha=0.3, axis='y')

    # 3. Unique pitches comparison
    ax = axes[1, 0]
    unique_p = [all_metrics[m].get('unique_pitches', 0) for m in models]
    ax.bar(range(len(models)), unique_p, color=colors[:len(models)], edgecolor='black')
    ax.set_title('Unique Pitches per Model', fontsize=13)
    ax.set_ylabel('Count')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.split(': ')[-1] for m in models], rotation=30, ha='right')
    ax.grid(True, alpha=0.3, axis='y')

    # 4. RLHF Before/After
    ax = axes[1, 1]
    categories = ['Before RLHF', 'After RLHF']
    means = [2.865, 2.880]  # From RLHF run
    bar_cols = ['#FF5722', '#4CAF50']
    b = ax.bar(categories, means, color=bar_cols, width=0.5, edgecolor='black')
    for bar, val in zip(b, means):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                f'{val:.2f}', ha='center', fontsize=12, fontweight='bold')
    ax.set_title('RLHF Impact on Human Score', fontsize=13)
    ax.set_ylabel('Average Score (1-5)')
    ax.set_ylim(0, 5.5)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Unsupervised Music Generation - Results Summary', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "results_summary.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Results summary saved to {save_path}")

    # ── Print Table ──
    print("\n" + "=" * 100)
    print("MODEL COMPARISON TABLE")
    print("=" * 100)
    fmt = "{:<22} {:<18} {:<16} {:<16} {:<10} {:<15}"
    print(fmt.format("Model", "Pitch Hist Sim", "Rhythm Div", "Repetition", "Notes", "Unique Pitches"))
    print("-" * 100)
    for name, m in all_metrics.items():
        phs = m.get('pitch_histogram_similarity', 'N/A')
        phs_str = f"{phs:.4f}" if isinstance(phs, float) else str(phs)
        print(fmt.format(
            name,
            phs_str,
            f"{m.get('rhythm_diversity', 0):.4f}",
            f"{m.get('repetition_ratio', 0):.4f}",
            str(m.get('num_notes', 0)),
            str(m.get('unique_pitches', 0))
        ))

    # ── Save CSV ──
    csv_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Pitch_Histogram_Similarity", "Rhythm_Diversity",
                          "Repetition_Ratio", "Num_Notes", "Unique_Pitches"])
        for name, m in all_metrics.items():
            phs = m.get('pitch_histogram_similarity', 'N/A')
            writer.writerow([
                name,
                f"{phs:.4f}" if isinstance(phs, float) else phs,
                f"{m.get('rhythm_diversity', 0):.4f}",
                f"{m.get('repetition_ratio', 0):.4f}",
                m.get('num_notes', 0),
                m.get('unique_pitches', 0)
            ])
    print(f"\nComparison CSV saved to {csv_path}")

    # ── Final count ──
    midi_files = [f for f in os.listdir(GENERATED_MIDI_DIR) if f.endswith('.mid')]
    plot_files = [f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')]
    print(f"\n  Total MIDI files: {len(midi_files)}")
    print(f"  Total plots: {len(plot_files)}")
    print("\nEVALUATION COMPLETE!")


if __name__ == "__main__":
    run_evaluation()
