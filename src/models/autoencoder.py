"""
Task 1: LSTM Autoencoder for Single-Genre Music Generation
Encoder: LSTM -> latent code z
Decoder: latent code z -> LSTM -> reconstructed sequence
Loss: MSE reconstruction loss
"""
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (AE_HIDDEN_DIM, AE_LATENT_DIM, AE_NUM_LAYERS, 
                         NUM_PITCHES, SEQUENCE_LENGTH)


class LSTMEncoder(nn.Module):
    """LSTM Encoder: maps input sequence to latent vector z."""
    
    def __init__(self, input_dim=NUM_PITCHES, hidden_dim=AE_HIDDEN_DIM, 
                 latent_dim=AE_LATENT_DIM, num_layers=AE_NUM_LAYERS):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0
        )
        self.fc_latent = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim) piano-roll sequences
        Returns:
            z: (batch, latent_dim) latent code
        """
        # LSTM encoding
        _, (h_n, _) = self.lstm(x)
        # Use last layer's hidden state
        h_last = h_n[-1]  # (batch, hidden_dim)
        z = self.fc_latent(h_last)  # (batch, latent_dim)
        return z


class LSTMDecoder(nn.Module):
    """LSTM Decoder: maps latent vector z back to sequence."""
    
    def __init__(self, output_dim=NUM_PITCHES, hidden_dim=AE_HIDDEN_DIM,
                 latent_dim=AE_LATENT_DIM, num_layers=AE_NUM_LAYERS,
                 seq_length=SEQUENCE_LENGTH):
        super().__init__()
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.fc_expand = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0
        )
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, z):
        """
        Args:
            z: (batch, latent_dim) latent code
        Returns:
            x_recon: (batch, seq_len, output_dim) reconstructed sequence
        """
        # Expand latent to hidden dim and repeat for seq_length
        h = self.fc_expand(z)  # (batch, hidden_dim)
        h_repeated = h.unsqueeze(1).repeat(1, self.seq_length, 1)  # (batch, seq_len, hidden_dim)
        
        # Decode through LSTM
        lstm_out, _ = self.lstm(h_repeated)  # (batch, seq_len, hidden_dim)
        x_recon = self.sigmoid(self.fc_out(lstm_out))  # (batch, seq_len, output_dim)
        return x_recon


class LSTMAutoencoder(nn.Module):
    """
    Complete LSTM Autoencoder for music generation.
    z = f_phi(X)  -  Encoder
    X_hat = g_theta(z)  -  Decoder
    L_AE = sum ||x_t - x_hat_t||^2  -  Reconstruction Loss
    """
    
    def __init__(self, input_dim=NUM_PITCHES, hidden_dim=AE_HIDDEN_DIM,
                 latent_dim=AE_LATENT_DIM, num_layers=AE_NUM_LAYERS,
                 seq_length=SEQUENCE_LENGTH):
        super().__init__()
        self.encoder = LSTMEncoder(input_dim, hidden_dim, latent_dim, num_layers)
        self.decoder = LSTMDecoder(input_dim, hidden_dim, latent_dim, num_layers, seq_length)
        self.latent_dim = latent_dim
    
    def forward(self, x):
        """Forward pass: encode then decode."""
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z
    
    def encode(self, x):
        """Encode input to latent space."""
        return self.encoder(x)
    
    def decode(self, z):
        """Decode latent vector to output."""
        return self.decoder(z)
    
    def generate(self, num_samples=1, device='cpu'):
        """Generate new music by sampling random latent codes."""
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim).to(device)
            generated = self.decoder(z)
        return generated


def reconstruction_loss(x, x_recon):
    """MSE reconstruction loss: L_AE = sum ||x_t - x_hat_t||^2"""
    return nn.MSELoss()(x_recon, x)


if __name__ == "__main__":
    # Quick test
    model = LSTMAutoencoder()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    x = torch.randn(4, SEQUENCE_LENGTH, NUM_PITCHES)
    x_recon, z = model(x)
    print(f"Input: {x.shape}")
    print(f"Latent: {z.shape}")
    print(f"Reconstructed: {x_recon.shape}")
    
    loss = reconstruction_loss(x, x_recon)
    print(f"Reconstruction loss: {loss.item():.4f}")
