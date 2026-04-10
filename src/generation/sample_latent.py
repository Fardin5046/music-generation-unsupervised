"""
Latent Space Sampling and Interpolation for AE/VAE models.
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (AE_LATENT_DIM, VAE_LATENT_DIM, PLOTS_DIR, 
                         GENERATED_MIDI_DIR, OUTPUT_DIR, SEQUENCE_LENGTH, NUM_PITCHES)
from src.generation.midi_export import piano_roll_to_midi


def sample_from_ae(model, num_samples=5, scale=1.0):
    """Sample from Autoencoder latent space."""
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim) * scale
        generated = model.decode(z)
    return generated.numpy()


def sample_from_vae(model, num_samples=8, scale=1.0):
    """Sample from VAE prior N(0, I)."""
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim) * scale
        generated = model.decode(z)
    return generated.numpy()


def latent_space_visualization(model, data_tensor, labels=None, 
                                model_name="model", use_vae=False):
    """
    Visualize latent space using 2D PCA or t-SNE.
    
    Args:
        model: trained AE or VAE model
        data_tensor: (N, seq_len, 128) tensor
        labels: optional labels for coloring
        model_name: name for saving
        use_vae: if True, use mu from VAE encoder
    """
    model.eval()
    with torch.no_grad():
        if use_vae:
            mu, log_var = model.encode(data_tensor)
            z = mu.numpy()
        else:
            z = model.encode(data_tensor).numpy()
    
    # PCA to 2D
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    z_2d = pca.fit_transform(z)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    scatter = ax.scatter(z_2d[:, 0], z_2d[:, 1], c=range(len(z_2d)), 
                         cmap='viridis', alpha=0.6, s=20)
    ax.set_title(f'{model_name} Latent Space (PCA)', fontsize=14)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    plt.colorbar(scatter, ax=ax, label='Sample Index')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, f"{model_name.lower()}_latent_space.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Latent space plot saved to {save_path}")
    return save_path


def interpolate_and_export(model, x1, x2, steps=8, model_name="model", use_vae=False):
    """
    Interpolate between two samples in latent space and export as MIDI.
    """
    model.eval()
    with torch.no_grad():
        if use_vae:
            mu1, _ = model.encode(x1.unsqueeze(0))
            mu2, _ = model.encode(x2.unsqueeze(0))
            z1, z2 = mu1, mu2
        else:
            z1 = model.encode(x1.unsqueeze(0))
            z2 = model.encode(x2.unsqueeze(0))
        
        results = []
        for alpha in np.linspace(0, 1, steps):
            z = (1 - alpha) * z1 + alpha * z2
            generated = model.decode(z)
            results.append(generated.squeeze(0).numpy())
    
    # Export each interpolation step
    for i, result in enumerate(results):
        pr = result.T
        pr = (pr > 0.3).astype(np.float32)
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"{model_name}_interp_{i+1}.mid")
        piano_roll_to_midi(pr, midi_path)
    
    return results
