# Unsupervised Neural Network for Multi-Genre Music Generation

**Course**: CSE425/EEE474 Neural Networks — Spring 2026

## Project Overview

This project implements unsupervised generative neural networks for music generation using the MAESTRO v3.0.0 MIDI dataset. Four increasingly complex models are developed:

| Task | Model | Goal |
|------|-------|------|
| Task 1 (Easy) | LSTM Autoencoder | Single-genre music reconstruction & generation |
| Task 2 (Medium) | Variational Autoencoder (VAE) | Multi-genre diversity with KL regularization |
| Task 3 (Hard) | Transformer Decoder | Long coherent sequence generation |
| Task 4 (Advanced) | RLHF Tuning | Human preference optimization |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python run_all.py
```

## Dataset

- **MAESTRO v3.0.0** — 1,276 classical piano MIDI performances
- Split: 962 train / 137 validation / 177 test
- Downloaded from [MAESTRO Dataset](https://magenta.tensorflow.org/datasets/maestro)

## Architecture

### Task 1: LSTM Autoencoder
- Encoder: LSTM(128→128) → Linear(128→32)
- Decoder: Linear(32→128) → LSTM(128→128) → Sigmoid
- Loss: MSE reconstruction `L_AE = ||X - X_hat||²`

### Task 2: VAE
- Reparameterization: `z = μ + σ⊙ε`
- Loss: `L_VAE = L_recon + β·D_KL(q(z|X) || p(z))`

### Task 3: Transformer
- Autoregressive decoder: `p(X) = ∏ p(xₜ|x<t)`
- Perplexity: `exp(L_TR / T)`

### Task 4: RLHF
- Policy gradient: `∇J(θ) = E[r·∇log p_θ(X)]`

## Baselines
- Random Note Generator
- First-order Markov Chain

## Evaluation Metrics
- Pitch Histogram Similarity: `H(p,q) = Σ|pᵢ - qᵢ|`
- Rhythm Diversity Score: `D = #unique_durations / #total_notes`
- Repetition Ratio: `R = #repeated_patterns / #total_patterns`

## Project Structure
```
music-generation-unsupervised/
├── run_all.py              # Master pipeline runner
├── requirements.txt
├── src/
│   ├── config.py           # Central configuration
│   ├── preprocessing/      # MIDI parsing, tokenization, piano-roll
│   ├── models/             # AE, VAE, Transformer architectures
│   ├── training/           # Training scripts for all tasks
│   ├── baselines/          # Random & Markov baselines
│   ├── evaluation/         # Metrics & visualization
│   └── generation/         # MIDI export & latent sampling
├── data/                   # Preprocessed data
├── outputs/                # Generated MIDI, plots, models
└── report/                 # Final report & diagrams
```

## Outputs
- `outputs/generated_midis/` — 30+ generated MIDI compositions
- `outputs/plots/` — Loss curves, histograms, comparisons
- `outputs/model_comparison.csv` — Quantitative results table
