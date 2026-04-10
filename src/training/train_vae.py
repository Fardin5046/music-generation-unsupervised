"""
Task 2 Training: Train the VAE for Multi-Genre Music Generation.
- VAE with reparameterization trick
- Beta-weighted KL divergence
- Latent interpolation experiment
- Generates 8 diverse MIDI samples
"""
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (VAE_EPOCHS, VAE_BATCH_SIZE, VAE_LEARNING_RATE, VAE_BETA,
                         VAE_NUM_SAMPLES, SPLIT_DIR, PLOTS_DIR, GENERATED_MIDI_DIR, OUTPUT_DIR)
from src.models.vae import MusicVAE, vae_loss
from src.generation.midi_export import piano_roll_to_midi


def train_vae():
    """Full training loop for VAE."""
    print("=" * 60)
    print("TASK 2: Training Variational Autoencoder (VAE)")
    print("=" * 60)
    
    # Load data
    train_data = np.load(os.path.join(SPLIT_DIR, "train_piano_roll.npy"))
    val_path = os.path.join(SPLIT_DIR, "validation_piano_roll.npy")
    val_data = np.load(val_path) if os.path.exists(val_path) else None
    
    print(f"Training data: {train_data.shape}")
    
    train_tensor = torch.FloatTensor(train_data)
    train_loader = DataLoader(
        TensorDataset(train_tensor, train_tensor),
        batch_size=VAE_BATCH_SIZE, shuffle=True
    )
    
    if val_data is not None and len(val_data) > 0:
        val_tensor = torch.FloatTensor(val_data)
        val_loader = DataLoader(
            TensorDataset(val_tensor, val_tensor),
            batch_size=VAE_BATCH_SIZE, shuffle=False
        )
    else:
        val_loader = None
    
    # Initialize model
    seq_length = train_data.shape[1]
    input_dim = train_data.shape[2]
    model = MusicVAE(input_dim=input_dim, seq_length=seq_length, beta=VAE_BETA)
    optimizer = torch.optim.Adam(model.parameters(), lr=VAE_LEARNING_RATE)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Epochs: {VAE_EPOCHS}, Beta: {VAE_BETA}")
    
    # Training
    train_total_losses = []
    train_recon_losses = []
    train_kl_losses = []
    val_total_losses = []
    
    for epoch in range(VAE_EPOCHS):
        model.train()
        epoch_total = 0.0
        epoch_recon = 0.0
        epoch_kl = 0.0
        num_batches = 0
        
        for x_batch, _ in train_loader:
            optimizer.zero_grad()
            x_recon, mu, log_var, z = model(x_batch)
            total, recon, kl = vae_loss(x_batch, x_recon, mu, log_var, VAE_BETA)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_total += total.item()
            epoch_recon += recon.item()
            epoch_kl += kl.item()
            num_batches += 1
        
        avg_total = epoch_total / num_batches
        avg_recon = epoch_recon / num_batches
        avg_kl = epoch_kl / num_batches
        train_total_losses.append(avg_total)
        train_recon_losses.append(avg_recon)
        train_kl_losses.append(avg_kl)
        
        # Validation
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            vb = 0
            with torch.no_grad():
                for x_val, _ in val_loader:
                    xr, mu, lv, _ = model(x_val)
                    tl, _, _ = vae_loss(x_val, xr, mu, lv, VAE_BETA)
                    val_loss += tl.item()
                    vb += 1
            avg_val = val_loss / max(vb, 1)
            val_total_losses.append(avg_val)
            print(f"Epoch [{epoch+1}/{VAE_EPOCHS}] Total: {avg_total:.6f} | Recon: {avg_recon:.6f} | KL: {avg_kl:.6f} | Val: {avg_val:.6f}")
        else:
            print(f"Epoch [{epoch+1}/{VAE_EPOCHS}] Total: {avg_total:.6f} | Recon: {avg_recon:.6f} | KL: {avg_kl:.6f}")
    
    # Save model
    model_path = os.path.join(OUTPUT_DIR, "vae_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    # Plot losses
    plot_vae_losses(train_total_losses, train_recon_losses, train_kl_losses, val_total_losses)
    
    # Generate samples
    generate_vae_samples(model, VAE_NUM_SAMPLES)
    
    # Latent interpolation experiment
    latent_interpolation_experiment(model, train_tensor)
    
    return model, train_total_losses


def plot_vae_losses(total_losses, recon_losses, kl_losses, val_losses):
    """Plot all VAE loss components."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Total loss
    axes[0].plot(total_losses, label='Train Total', color='#2196F3', linewidth=2)
    if val_losses:
        axes[0].plot(val_losses, label='Val Total', color='#FF5722', linewidth=2)
    axes[0].set_title('Total VAE Loss', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Reconstruction loss
    axes[1].plot(recon_losses, label='Recon Loss', color='#4CAF50', linewidth=2)
    axes[1].set_title('Reconstruction Loss', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MSE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # KL divergence
    axes[2].plot(kl_losses, label='KL Divergence', color='#FF9800', linewidth=2)
    axes[2].set_title('KL Divergence', fontsize=13)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('KL')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "vae_loss_curves.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"VAE loss curves saved to {save_path}")


def generate_vae_samples(model, num_samples=8):
    """Generate diverse MIDI samples by sampling from prior N(0,I)."""
    print(f"\nGenerating {num_samples} VAE MIDI samples from prior...")
    model.eval()
    
    generated = model.generate(num_samples=num_samples)
    generated_np = generated.detach().numpy()
    
    for i in range(num_samples):
        piano_roll = generated_np[i].T
        piano_roll = (piano_roll > 0.3).astype(np.float32)
        
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"vae_sample_{i+1}.mid")
        piano_roll_to_midi(piano_roll, midi_path)
        print(f"  Generated: {midi_path}")


def latent_interpolation_experiment(model, train_tensor):
    """Perform latent space interpolation between two real samples."""
    print("\nRunning latent interpolation experiment...")
    model.eval()
    
    # Pick two distinct samples
    idx1, idx2 = 0, min(len(train_tensor) - 1, 50)
    x1 = train_tensor[idx1]
    x2 = train_tensor[idx2]
    
    interpolations = model.interpolate(x1, x2, steps=8)
    interp_np = interpolations.detach().numpy()
    
    for i in range(len(interp_np)):
        piano_roll = interp_np[i].T
        piano_roll = (piano_roll > 0.3).astype(np.float32)
        
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"vae_interpolation_{i+1}.mid")
        piano_roll_to_midi(piano_roll, midi_path)
    
    # Plot the interpolation as a heatmap grid
    fig, axes = plt.subplots(2, 4, figsize=(16, 6))
    for i, ax in enumerate(axes.flat):
        if i < len(interp_np):
            ax.imshow(interp_np[i].T, aspect='auto', origin='lower', cmap='magma')
            ax.set_title(f'α={i/(len(interp_np)-1):.2f}', fontsize=10)
            ax.set_xlabel('Time')
            ax.set_ylabel('Pitch')
    plt.suptitle('VAE Latent Space Interpolation', fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "vae_latent_interpolation.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Latent interpolation plot saved to {save_path}")


if __name__ == "__main__":
    train_vae()
