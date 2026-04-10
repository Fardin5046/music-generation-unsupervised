"""
Task 2: Variational Autoencoder (VAE) for Multi-Genre Music Generation
Extends the LSTM Autoencoder with:
- Reparameterization trick: z = mu + sigma * epsilon
- KL divergence loss for latent regularization
- Beta-VAE formulation: L_VAE = L_recon + beta * D_KL
"""
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (VAE_HIDDEN_DIM, VAE_LATENT_DIM, VAE_NUM_LAYERS,
                         VAE_BETA, NUM_PITCHES, SEQUENCE_LENGTH)


class VAEEncoder(nn.Module):
    """VAE Encoder: maps input to mean and log-variance of latent distribution."""
    
    def __init__(self, input_dim=NUM_PITCHES, hidden_dim=VAE_HIDDEN_DIM,
                 latent_dim=VAE_LATENT_DIM, num_layers=VAE_NUM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        # Two separate heads for mu and log_var
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            mu: (batch, latent_dim) mean of q(z|X)
            log_var: (batch, latent_dim) log-variance of q(z|X)
        """
        _, (h_n, _) = self.lstm(x)
        h_last = h_n[-1]
        mu = self.fc_mu(h_last)
        log_var = self.fc_logvar(h_last)
        return mu, log_var


class VAEDecoder(nn.Module):
    """VAE Decoder: maps latent vector z to reconstructed sequence."""
    
    def __init__(self, output_dim=NUM_PITCHES, hidden_dim=VAE_HIDDEN_DIM,
                 latent_dim=VAE_LATENT_DIM, num_layers=VAE_NUM_LAYERS,
                 seq_length=SEQUENCE_LENGTH):
        super().__init__()
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        
        self.fc_expand = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, z):
        """
        Args:
            z: (batch, latent_dim)
        Returns:
            x_recon: (batch, seq_len, output_dim)
        """
        h = self.fc_expand(z)
        h_repeated = h.unsqueeze(1).repeat(1, self.seq_length, 1)
        lstm_out, _ = self.lstm(h_repeated)
        x_recon = self.sigmoid(self.fc_out(lstm_out))
        return x_recon


class MusicVAE(nn.Module):
    """
    Variational Autoencoder for Multi-Genre Music Generation.
    
    q_phi(z|X) = N(mu(X), sigma(X))
    z = mu + sigma * epsilon, epsilon ~ N(0, I)
    L_VAE = L_recon + beta * D_KL(q(z|X) || p(z))
    """
    
    def __init__(self, input_dim=NUM_PITCHES, hidden_dim=VAE_HIDDEN_DIM,
                 latent_dim=VAE_LATENT_DIM, num_layers=VAE_NUM_LAYERS,
                 seq_length=SEQUENCE_LENGTH, beta=VAE_BETA):
        super().__init__()
        self.encoder = VAEEncoder(input_dim, hidden_dim, latent_dim, num_layers)
        self.decoder = VAEDecoder(input_dim, hidden_dim, latent_dim, num_layers, seq_length)
        self.latent_dim = latent_dim
        self.beta = beta
    
    def reparameterize(self, mu, log_var):
        """
        Reparameterization trick: z = mu + sigma * epsilon
        Allows gradients to flow through the sampling operation.
        """
        std = torch.exp(0.5 * log_var)
        epsilon = torch.randn_like(std)
        z = mu + std * epsilon
        return z
    
    def forward(self, x):
        """
        Full forward pass:
        1. Encode to get mu, log_var
        2. Sample z via reparameterization
        3. Decode to reconstruct
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decoder(z)
        return x_recon, mu, log_var, z
    
    def encode(self, x):
        """Encode input to latent distribution parameters."""
        return self.encoder(x)
    
    def decode(self, z):
        """Decode latent vector."""
        return self.decoder(z)
    
    def generate(self, num_samples=1, device='cpu'):
        """Generate by sampling from prior p(z) = N(0, I)."""
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim).to(device)
            generated = self.decoder(z)
        return generated
    
    def interpolate(self, x1, x2, steps=8, device='cpu'):
        """
        Latent space interpolation between two input sequences.
        Used for showing smooth transitions in latent space.
        """
        with torch.no_grad():
            mu1, _ = self.encoder(x1.unsqueeze(0).to(device))
            mu2, _ = self.encoder(x2.unsqueeze(0).to(device))
            
            interpolations = []
            for alpha in torch.linspace(0, 1, steps):
                z = (1 - alpha) * mu1 + alpha * mu2
                generated = self.decoder(z)
                interpolations.append(generated.squeeze(0))
            
            return torch.stack(interpolations)


def vae_loss(x, x_recon, mu, log_var, beta=VAE_BETA):
    """
    VAE loss function:
    L_VAE = L_recon + beta * D_KL(q(z|X) || p(z))
    
    Where D_KL for Gaussian:
    D_KL = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    """
    # Reconstruction loss (MSE)
    recon_loss = nn.MSELoss(reduction='mean')(x_recon, x)
    
    # KL divergence: -0.5 * sum(1 + log_var - mu^2 - var)
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    
    # Total VAE loss
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss


if __name__ == "__main__":
    model = MusicVAE()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    x = torch.randn(4, SEQUENCE_LENGTH, NUM_PITCHES)
    x_recon, mu, log_var, z = model(x)
    print(f"Input: {x.shape}")
    print(f"Mu: {mu.shape}, LogVar: {log_var.shape}")
    print(f"Latent z: {z.shape}")
    print(f"Reconstructed: {x_recon.shape}")
    
    total, recon, kl = vae_loss(x, x_recon, mu, log_var)
    print(f"Total loss: {total.item():.4f}")
    print(f"Recon loss: {recon.item():.4f}")
    print(f"KL loss: {kl.item():.4f}")
