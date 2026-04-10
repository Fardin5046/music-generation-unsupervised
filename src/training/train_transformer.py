"""
Task 3 Training: Train the Transformer for Long-Horizon Music Generation.
- Autoregressive next-token prediction
- Cross-entropy loss with perplexity tracking
- Generates 10 long compositions
"""
import os
import sys
import math
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (TF_EPOCHS, TF_BATCH_SIZE, TF_LEARNING_RATE, TF_NUM_SAMPLES,
                         TF_GEN_LENGTH, TOKEN_SEQ_LENGTH, VOCAB_SIZE,
                         SPLIT_DIR, PROCESSED_DIR, PLOTS_DIR, GENERATED_MIDI_DIR, OUTPUT_DIR)
from src.models.transformer import MusicTransformer, transformer_loss, compute_perplexity
from src.generation.midi_export import tokens_to_midi


def prepare_token_data():
    """Load or create token sequences from piano-roll data."""
    token_path = os.path.join(PROCESSED_DIR, "token_sequences.npy")
    
    if os.path.exists(token_path):
        sequences = np.load(token_path)
        print(f"Loaded token sequences: {sequences.shape}")
    else:
        # Create from piano-roll data
        print("Creating token sequences from piano-roll data...")
        from src.preprocessing.tokenizer import create_token_sequences
        
        train_pr = np.load(os.path.join(SPLIT_DIR, "train_piano_roll.npy"))
        # Convert (N, seq_len, 128) -> list of (128, seq_len) piano rolls
        piano_rolls = [train_pr[i].T for i in range(len(train_pr))]
        
        sequences = create_token_sequences(piano_rolls, seq_length=TOKEN_SEQ_LENGTH)
        np.save(token_path, sequences)
        print(f"Created and saved {len(sequences)} token sequences")
    
    return sequences


def train_transformer():
    """Full training loop for Transformer."""
    print("=" * 60)
    print("TASK 3: Training Transformer Music Generator")
    print("=" * 60)
    
    # Load tokenized data
    sequences = prepare_token_data()
    
    if len(sequences) == 0:
        print("ERROR: No token sequences available!")
        return None, [], []
    
    # Create DataLoader
    seq_tensor = torch.LongTensor(sequences)
    dataset = TensorDataset(seq_tensor)
    loader = DataLoader(dataset, batch_size=TF_BATCH_SIZE, shuffle=True)
    
    # Initialize model
    model = MusicTransformer(
        vocab_size=VOCAB_SIZE,
        max_seq_len=TOKEN_SEQ_LENGTH
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=TF_LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Epochs: {TF_EPOCHS}, Sequences: {len(sequences)}")
    
    # Training
    train_losses = []
    perplexities = []
    
    for epoch in range(TF_EPOCHS):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for (batch,) in loader:
            optimizer.zero_grad()
            logits = model(batch)
            loss = transformer_loss(logits, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        scheduler.step()
        
        avg_loss = epoch_loss / num_batches
        ppl = compute_perplexity(avg_loss)
        train_losses.append(avg_loss)
        perplexities.append(ppl)
        
        print(f"Epoch [{epoch+1}/{TF_EPOCHS}] Loss: {avg_loss:.4f} | Perplexity: {ppl:.2f}")
    
    # Save model
    model_path = os.path.join(OUTPUT_DIR, "transformer_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    # Plot loss and perplexity
    plot_transformer_metrics(train_losses, perplexities)
    
    # Generate samples
    generate_transformer_samples(model, TF_NUM_SAMPLES)
    
    return model, train_losses, perplexities


def plot_transformer_metrics(losses, perplexities):
    """Plot training loss and perplexity curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(losses, color='#2196F3', linewidth=2)
    ax1.set_title('Transformer Training Loss', fontsize=13)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(perplexities, color='#E91E63', linewidth=2)
    ax2.set_title('Perplexity', fontsize=13)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Perplexity')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "transformer_metrics.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Transformer metrics saved to {save_path}")


def generate_transformer_samples(model, num_samples=10):
    """Generate long compositions by iterative sampling."""
    print(f"\nGenerating {num_samples} Transformer compositions...")
    model.eval()
    
    for i in range(num_samples):
        # Start with a random seed pitch
        start = torch.randint(30, 90, (1, 3))  # 3 starting notes
        generated = model.generate(
            start_tokens=start,
            max_length=TF_GEN_LENGTH,
            temperature=0.8,
            top_k=20
        )
        
        tokens = generated[0].detach().numpy()
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"transformer_sample_{i+1}.mid")
        tokens_to_midi(tokens, midi_path)
        print(f"  Generated: {midi_path} ({len(tokens)} tokens)")


if __name__ == "__main__":
    train_transformer()
