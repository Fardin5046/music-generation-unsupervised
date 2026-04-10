"""
Task 1 Training: Train the LSTM Autoencoder on single-genre piano-roll data.
- Loads preprocessed piano-roll windows
- Trains with MSE reconstruction loss
- Saves loss curves and model checkpoint
- Generates 5 MIDI samples
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (AE_EPOCHS, AE_BATCH_SIZE, AE_LEARNING_RATE, AE_NUM_SAMPLES,
                         SPLIT_DIR, PLOTS_DIR, GENERATED_MIDI_DIR, OUTPUT_DIR)
from src.models.autoencoder import LSTMAutoencoder, reconstruction_loss
from src.generation.midi_export import piano_roll_to_midi


def load_train_data():
    """Load preprocessed training data."""
    train_path = os.path.join(SPLIT_DIR, "train_piano_roll.npy")
    val_path = os.path.join(SPLIT_DIR, "validation_piano_roll.npy")
    
    train_data = np.load(train_path)
    val_data = np.load(val_path) if os.path.exists(val_path) else None
    
    print(f"Training data: {train_data.shape}")
    if val_data is not None:
        print(f"Validation data: {val_data.shape}")
    
    return train_data, val_data


def train_autoencoder():
    """Full training loop for LSTM Autoencoder."""
    print("=" * 60)
    print("TASK 1: Training LSTM Autoencoder")
    print("=" * 60)
    
    # Load data
    train_data, val_data = load_train_data()
    
    # Create DataLoader
    train_tensor = torch.FloatTensor(train_data)
    train_dataset = TensorDataset(train_tensor, train_tensor)  # input = target
    train_loader = DataLoader(train_dataset, batch_size=AE_BATCH_SIZE, shuffle=True)
    
    if val_data is not None and len(val_data) > 0:
        val_tensor = torch.FloatTensor(val_data)
        val_dataset = TensorDataset(val_tensor, val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=AE_BATCH_SIZE, shuffle=False)
    else:
        val_loader = None
    
    # Initialize model
    seq_length = train_data.shape[1]
    input_dim = train_data.shape[2]
    model = LSTMAutoencoder(input_dim=input_dim, seq_length=seq_length)
    optimizer = torch.optim.Adam(model.parameters(), lr=AE_LEARNING_RATE)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Epochs: {AE_EPOCHS}, Batch size: {AE_BATCH_SIZE}, LR: {AE_LEARNING_RATE}")
    
    # Training loop
    train_losses = []
    val_losses = []
    
    for epoch in range(AE_EPOCHS):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for x_batch, _ in train_loader:
            optimizer.zero_grad()
            x_recon, z = model(x_batch)
            loss = reconstruction_loss(x_batch, x_recon)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_train_loss = epoch_loss / num_batches
        train_losses.append(avg_train_loss)
        
        # Validation
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for x_val, _ in val_loader:
                    x_recon_val, _ = model(x_val)
                    vloss = reconstruction_loss(x_val, x_recon_val)
                    val_loss += vloss.item()
                    val_batches += 1
            avg_val_loss = val_loss / max(val_batches, 1)
            val_losses.append(avg_val_loss)
            print(f"Epoch [{epoch+1}/{AE_EPOCHS}] Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
        else:
            print(f"Epoch [{epoch+1}/{AE_EPOCHS}] Train Loss: {avg_train_loss:.6f}")
    
    # Save model
    model_path = os.path.join(OUTPUT_DIR, "autoencoder_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    # Plot loss curves
    plot_loss_curve(train_losses, val_losses, "Autoencoder")
    
    # Generate samples
    generate_ae_samples(model, AE_NUM_SAMPLES)
    
    return model, train_losses, val_losses


def plot_loss_curve(train_losses, val_losses, model_name):
    """Plot and save training loss curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='#2196F3', linewidth=2)
    if val_losses:
        plt.plot(val_losses, label='Validation Loss', color='#FF5722', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Reconstruction Loss (MSE)', fontsize=12)
    plt.title(f'{model_name} - Reconstruction Loss Curve', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(PLOTS_DIR, f"{model_name.lower()}_loss_curve.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss curve saved to {save_path}")


def generate_ae_samples(model, num_samples=5):
    """Generate MIDI samples from random latent codes."""
    print(f"\nGenerating {num_samples} MIDI samples...")
    model.eval()
    
    generated = model.generate(num_samples=num_samples)
    generated_np = generated.detach().numpy()
    
    for i in range(num_samples):
        # Convert (seq_len, 128) -> (128, seq_len) for piano_roll_to_midi
        piano_roll = generated_np[i].T
        # Binarize with threshold
        piano_roll = (piano_roll > 0.3).astype(np.float32)
        
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"ae_sample_{i+1}.mid")
        piano_roll_to_midi(piano_roll, midi_path)
        print(f"  Generated: {midi_path}")


if __name__ == "__main__":
    train_autoencoder()
