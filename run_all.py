"""
═══════════════════════════════════════════════════════════════════
 Unsupervised Neural Network for Multi-Genre Music Generation
 CSE425/EEE474 Neural Networks - Spring 2026
 
 Master Runner Script: Executes the full pipeline
 1. Data Preprocessing (MIDI → Piano-Roll → Windows)
 2. Baseline Models (Random + Markov Chain)
 3. Task 1: LSTM Autoencoder
 4. Task 2: Variational Autoencoder (VAE)
 5. Task 3: Transformer Music Generator
 6. Task 4: RLHF Human Preference Tuning
 7. Comprehensive Evaluation & Comparison
═══════════════════════════════════════════════════════════════════
"""
import os
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (SPLIT_DIR, PROCESSED_DIR, PLOTS_DIR, GENERATED_MIDI_DIR, 
                         OUTPUT_DIR, SEQUENCE_LENGTH, NUM_PITCHES, TOKEN_SEQ_LENGTH,
                         VOCAB_SIZE, AE_LATENT_DIM, VAE_LATENT_DIM)


def step_1_preprocessing():
    """Step 1: Preprocess MIDI data into piano-roll windows."""
    print("\n" + "═" * 70)
    print("  STEP 1: DATA PREPROCESSING")
    print("═" * 70)
    
    from src.preprocessing.piano_roll import process_all_data, load_processed_data
    
    train_path = os.path.join(SPLIT_DIR, "train_piano_roll.npy")
    if os.path.exists(train_path):
        print("Preprocessed data already exists. Loading...")
        datasets = load_processed_data()
    else:
        datasets = process_all_data()
    
    # Also prepare token sequences for Transformer
    from src.preprocessing.tokenizer import create_token_sequences
    
    token_path = os.path.join(PROCESSED_DIR, "token_sequences.npy")
    if not os.path.exists(token_path):
        print("\nCreating token sequences for Transformer...")
        train_data = datasets.get('train', np.load(train_path))
        piano_rolls = [train_data[i].T for i in range(len(train_data))]
        sequences = create_token_sequences(piano_rolls, seq_length=TOKEN_SEQ_LENGTH)
        np.save(token_path, sequences)
        print(f"Saved {len(sequences)} token sequences")
    else:
        sequences = np.load(token_path)
        print(f"Token sequences already exist: {sequences.shape}")
    
    return datasets


def step_2_baselines():
    """Step 2: Run baseline models."""
    print("\n" + "═" * 70)
    print("  STEP 2: BASELINE MODELS")
    print("═" * 70)
    
    # Random generator
    from src.baselines.random_generator import generate_random_samples
    print("\n--- Random Note Generator ---")
    generate_random_samples(5)
    
    # Markov chain
    from src.baselines.markov_chain import train_and_generate_markov
    print("\n--- Markov Chain Model ---")
    markov = train_and_generate_markov(5)
    
    return markov


def step_3_task1_autoencoder():
    """Step 3: Train LSTM Autoencoder (Task 1)."""
    print("\n" + "═" * 70)
    print("  STEP 3: TASK 1 - LSTM AUTOENCODER")
    print("═" * 70)
    
    from src.training.train_ae import train_autoencoder
    model, train_losses, val_losses = train_autoencoder()
    return model, train_losses, val_losses


def step_4_task2_vae():
    """Step 4: Train VAE (Task 2)."""
    print("\n" + "═" * 70)
    print("  STEP 4: TASK 2 - VARIATIONAL AUTOENCODER (VAE)")
    print("═" * 70)
    
    from src.training.train_vae import train_vae
    model, losses = train_vae()
    return model, losses


def step_5_task3_transformer():
    """Step 5: Train Transformer (Task 3)."""
    print("\n" + "═" * 70)
    print("  STEP 5: TASK 3 - TRANSFORMER MUSIC GENERATOR")  
    print("═" * 70)
    
    from src.training.train_transformer import train_transformer
    model, losses, perplexities = train_transformer()
    return model, losses, perplexities


def step_6_task4_rlhf():
    """Step 6: RLHF tuning (Task 4)."""
    print("\n" + "═" * 70)
    print("  STEP 6: TASK 4 - RLHF HUMAN PREFERENCE TUNING")
    print("═" * 70)
    
    from src.training.train_rlhf import train_rlhf
    model, rewards, before, after = train_rlhf()
    return model, rewards, before, after


def step_7_evaluation(ae_losses=None, vae_losses=None, tf_losses=None, tf_perplexities=None,
                      rlhf_before=None, rlhf_after=None):
    """Step 7: Comprehensive evaluation and comparison."""
    print("\n" + "═" * 70)
    print("  STEP 7: COMPREHENSIVE EVALUATION")
    print("═" * 70)
    
    from src.evaluation.metrics import compute_all_metrics, compute_token_metrics
    from src.evaluation.pitch_histogram import (compute_chroma_histogram, 
                                                extract_pitches_from_piano_roll,
                                                plot_pitch_histogram_comparison)
    from src.evaluation.rhythm_score import analyze_rhythm, plot_rhythm_comparison
    
    # Load real data for reference
    train_data = np.load(os.path.join(SPLIT_DIR, "train_piano_roll.npy"))
    real_sample = train_data[0]  # (seq_len, 128)
    real_pitches = extract_pitches_from_piano_roll(real_sample)
    real_chroma = compute_chroma_histogram(real_pitches)
    real_rhythm = analyze_rhythm(real_sample.T)
    
    # ── Evaluate each model ──
    all_metrics = {}
    all_chromas = [real_chroma]
    all_labels = ['Real Data']
    all_rhythms = [real_rhythm]
    rhythm_labels = ['Real Data']
    
    # Random baseline
    from src.baselines.random_generator import generate_random_piano_roll
    random_pr = generate_random_piano_roll()
    random_metrics = compute_all_metrics(random_pr, real_sample.T)
    random_pitches = extract_pitches_from_piano_roll(random_pr)
    random_chroma = compute_chroma_histogram(random_pitches)
    random_rhythm = analyze_rhythm(random_pr)
    all_metrics['Random'] = random_metrics
    all_chromas.append(random_chroma)
    all_labels.append('Random')
    all_rhythms.append(random_rhythm)
    rhythm_labels.append('Random')
    
    # Markov baseline
    from src.baselines.markov_chain import MarkovChainMusic
    markov = MarkovChainMusic()
    markov.train(train_data[:50])
    markov_pr = markov.generate_sequence()
    markov_metrics = compute_all_metrics(markov_pr, real_sample.T)
    markov_pitches = extract_pitches_from_piano_roll(markov_pr)
    markov_chroma = compute_chroma_histogram(markov_pitches)
    markov_rhythm = analyze_rhythm(markov_pr)
    all_metrics['Markov'] = markov_metrics
    all_chromas.append(markov_chroma)
    all_labels.append('Markov')
    all_rhythms.append(markov_rhythm)
    rhythm_labels.append('Markov')
    
    # AE model
    ae_model_path = os.path.join(OUTPUT_DIR, "autoencoder_model.pt")
    if os.path.exists(ae_model_path):
        from src.models.autoencoder import LSTMAutoencoder
        ae_model = LSTMAutoencoder(input_dim=NUM_PITCHES, seq_length=train_data.shape[1])
        ae_model.load_state_dict(torch.load(ae_model_path, weights_only=True))
        ae_gen = ae_model.generate(1).detach().numpy()[0]
        ae_pr = (ae_gen.T > 0.3).astype(np.float32)
        ae_metrics = compute_all_metrics(ae_pr, real_sample.T)
        ae_pitches = extract_pitches_from_piano_roll(ae_pr)
        ae_chroma = compute_chroma_histogram(ae_pitches)
        ae_rhythm = analyze_rhythm(ae_pr)
        all_metrics['Autoencoder'] = ae_metrics
        all_chromas.append(ae_chroma)
        all_labels.append('Autoencoder')
        all_rhythms.append(ae_rhythm)
        rhythm_labels.append('Autoencoder')
    
    # VAE model
    vae_model_path = os.path.join(OUTPUT_DIR, "vae_model.pt")
    if os.path.exists(vae_model_path):
        from src.models.vae import MusicVAE
        vae_model = MusicVAE(input_dim=NUM_PITCHES, seq_length=train_data.shape[1])
        vae_model.load_state_dict(torch.load(vae_model_path, weights_only=True))
        vae_gen = vae_model.generate(1).detach().numpy()[0]
        vae_pr = (vae_gen.T > 0.3).astype(np.float32)
        vae_metrics = compute_all_metrics(vae_pr, real_sample.T)
        vae_pitches = extract_pitches_from_piano_roll(vae_pr)
        vae_chroma = compute_chroma_histogram(vae_pitches)
        vae_rhythm = analyze_rhythm(vae_pr)
        all_metrics['VAE'] = vae_metrics
        all_chromas.append(vae_chroma)
        all_labels.append('VAE')
        all_rhythms.append(vae_rhythm)
        rhythm_labels.append('VAE')
    
    # ── Generate comparison plots ──
    print("\nGenerating comparison plots...")
    
    # Pitch histogram comparison
    plot_pitch_histogram_comparison(all_chromas, all_labels)
    
    # Rhythm comparison
    plot_rhythm_comparison(all_rhythms, rhythm_labels)
    
    # ── Print comparison table ──
    print("\n" + "=" * 90)
    print("MODEL COMPARISON TABLE")
    print("=" * 90)
    print(f"{'Model':<20} {'Pitch Hist Sim':<16} {'Rhythm Div':<14} {'Repetition':<14} {'Notes':<10} {'Unique Pitches':<15}")
    print("-" * 90)
    
    for model_name, metrics in all_metrics.items():
        print(f"{model_name:<20} "
              f"{metrics.get('pitch_histogram_similarity', 'N/A'):<16.4f} "
              f"{metrics.get('rhythm_diversity', 0):<14.4f} "
              f"{metrics.get('repetition_ratio', 0):<14.4f} "
              f"{metrics.get('num_notes', 0):<10} "
              f"{metrics.get('unique_pitches', 0):<15}")
    
    # ── Save comparison table as CSV ──
    import csv
    csv_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Model', 'Pitch_Histogram_Similarity', 'Rhythm_Diversity', 
                          'Repetition_Ratio', 'Num_Notes', 'Unique_Pitches'])
        for model_name, metrics in all_metrics.items():
            writer.writerow([
                model_name,
                f"{metrics.get('pitch_histogram_similarity', 'N/A'):.4f}",
                f"{metrics.get('rhythm_diversity', 0):.4f}",
                f"{metrics.get('repetition_ratio', 0):.4f}",
                metrics.get('num_notes', 0),
                metrics.get('unique_pitches', 0)
            ])
    print(f"\nComparison table saved to {csv_path}")
    
    # ── Summary performance plot ──
    plot_summary(all_metrics, ae_losses, vae_losses, tf_perplexities, rlhf_before, rlhf_after)
    
    return all_metrics


def plot_summary(all_metrics, ae_losses=None, vae_losses=None, perplexities=None,
                 rlhf_before=None, rlhf_after=None):
    """Create a comprehensive summary plot."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Loss curves comparison
    ax = axes[0, 0]
    if ae_losses:
        ax.plot(ae_losses, label='AE Train Loss', color='#2196F3', linewidth=2)
    if vae_losses:
        ax.plot(vae_losses, label='VAE Total Loss', color='#4CAF50', linewidth=2)
    ax.set_title('Training Loss Comparison', fontsize=13)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Perplexity (Transformer)
    ax = axes[0, 1]
    if perplexities:
        ax.plot(perplexities, color='#E91E63', linewidth=2)
        ax.set_title('Transformer Perplexity', fontsize=13)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Perplexity')
    else:
        ax.text(0.5, 0.5, 'No Transformer data', ha='center', va='center', fontsize=14)
        ax.set_title('Transformer Perplexity', fontsize=13)
    ax.grid(True, alpha=0.3)
    
    # 3. Metrics comparison bar chart
    ax = axes[1, 0]
    if all_metrics:
        models = list(all_metrics.keys())
        rhythm_divs = [all_metrics[m].get('rhythm_diversity', 0) for m in models]
        colors = ['#FF5722', '#FF9800', '#2196F3', '#4CAF50', '#9C27B0', '#00BCD4']
        ax.bar(models, rhythm_divs, color=colors[:len(models)], edgecolor='black')
        ax.set_title('Rhythm Diversity Comparison', fontsize=13)
        ax.set_ylabel('Diversity Score')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. RLHF Before/After
    ax = axes[1, 1]
    if rlhf_before is not None and rlhf_after is not None:
        categories = ['Before RLHF', 'After RLHF']
        means = [rlhf_before, rlhf_after]
        bars = ax.bar(categories, means, color=['#FF5722', '#4CAF50'], 
                      width=0.5, edgecolor='black')
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                    f'{val:.2f}', ha='center', fontsize=12, fontweight='bold')
        ax.set_title('RLHF Impact', fontsize=13)
        ax.set_ylabel('Average Score')
        ax.set_ylim(0, 5.5)
    else:
        ax.text(0.5, 0.5, 'No RLHF data', ha='center', va='center', fontsize=14)
        ax.set_title('RLHF Impact', fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Unsupervised Music Generation - Results Summary', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "results_summary.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Results summary saved to {save_path}")


def main():
    """Run the complete pipeline."""
    start_time = time.time()
    
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  UNSUPERVISED NEURAL NETWORK FOR MULTI-GENRE MUSIC GENERATION  ║")
    print("║  CSE425/EEE474 Neural Networks - Spring 2026                   ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    
    # Step 1: Preprocessing
    datasets = step_1_preprocessing()
    
    # Step 2: Baselines
    markov = step_2_baselines()
    
    # Step 3: Task 1 - Autoencoder
    ae_model, ae_losses, ae_val_losses = step_3_task1_autoencoder()
    
    # Step 4: Task 2 - VAE
    vae_model, vae_losses = step_4_task2_vae()
    
    # Step 5: Task 3 - Transformer
    tf_model, tf_losses, tf_perplexities = step_5_task3_transformer()
    
    # Step 6: Task 4 - RLHF
    rlhf_model, rlhf_rewards, rlhf_before, rlhf_after = step_6_task4_rlhf()
    
    # Step 7: Evaluation
    all_metrics = step_7_evaluation(
        ae_losses=ae_losses,
        vae_losses=vae_losses,
        tf_losses=tf_losses,
        tf_perplexities=tf_perplexities,
        rlhf_before=rlhf_before,
        rlhf_after=rlhf_after
    )
    
    # Summary
    elapsed = time.time() - start_time
    print("\n" + "═" * 70)
    print(f"  PIPELINE COMPLETE! Total time: {elapsed:.1f}s ({elapsed/60:.1f} minutes)")
    print("═" * 70)
    
    # Count outputs
    midi_count = len([f for f in os.listdir(GENERATED_MIDI_DIR) if f.endswith('.mid')])
    plot_count = len([f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')])
    
    print(f"\n  Generated MIDI files: {midi_count}")
    print(f"  Generated plots: {plot_count}")
    print(f"  Model checkpoints saved in: {OUTPUT_DIR}")
    print(f"  Plots saved in: {PLOTS_DIR}")
    print(f"  MIDI files saved in: {GENERATED_MIDI_DIR}")


if __name__ == "__main__":
    main()
