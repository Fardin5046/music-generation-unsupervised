"""
Task 3: Transformer-Based Music Generator
Autoregressive decoder that generates music token-by-token.
p(X) = product_{t=1}^{T} p(x_t | x_{<t})
Loss: L_TR = -sum log p_theta(x_t | x_{<t})
Perplexity = exp(L_TR / T)
"""
import math
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (TF_D_MODEL, TF_NHEAD, TF_NUM_LAYERS, TF_DIM_FF,
                         TF_DROPOUT, VOCAB_SIZE, TOKEN_SEQ_LENGTH)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer."""
    
    def __init__(self, d_model=TF_D_MODEL, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """x: (batch, seq_len, d_model)"""
        return x + self.pe[:, :x.size(1), :]


class MusicTransformer(nn.Module):
    """
    Transformer decoder for autoregressive music generation.
    
    Architecture:
    - Token embedding + Positional encoding
    - Transformer decoder layers with causal masking
    - Linear output head for next-token prediction
    
    p(X) = prod_{t=1}^{T} p(x_t | x_{<t})
    """
    
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=TF_D_MODEL, 
                 nhead=TF_NHEAD, num_layers=TF_NUM_LAYERS,
                 dim_ff=TF_DIM_FF, dropout=TF_DROPOUT,
                 max_seq_len=TOKEN_SEQ_LENGTH):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, 512)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )
        
        # Output projection
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small random values."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def _generate_causal_mask(self, sz, device):
        """Generate causal attention mask (upper triangular)."""
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
        return mask
    
    def forward(self, x, memory=None):
        """
        Forward pass for training.
        
        Args:
            x: (batch, seq_len) token indices
            memory: optional encoder memory (not used in decoder-only)
        
        Returns:
            logits: (batch, seq_len, vocab_size) next-token predictions
        """
        seq_len = x.size(1)
        device = x.device
        
        # Embedding + positional encoding
        h = self.embedding(x) * math.sqrt(self.d_model)
        h = self.pos_encoding(h)
        h = self.dropout(h)
        
        # Causal mask
        tgt_mask = self._generate_causal_mask(seq_len, device)
        
        # Use self-attention only (decoder-only transformer)
        # Create dummy memory as zeros
        if memory is None:
            memory = torch.zeros(x.size(0), 1, self.d_model, device=device)
        
        # Transformer decoder
        output = self.transformer_decoder(h, memory, tgt_mask=tgt_mask)
        
        # Project to vocabulary
        logits = self.fc_out(output)
        
        return logits
    
    def generate(self, start_tokens=None, max_length=200, temperature=1.0, 
                 top_k=0, device='cpu'):
        """
        Autoregressive generation: x_t ~ p_theta(x_t | x_{<t})
        
        Args:
            start_tokens: (batch, start_len) initial tokens
            max_length: maximum generation length
            temperature: sampling temperature
            top_k: if > 0, only sample from top-k tokens
            device: computation device
        
        Returns:
            generated: (batch, max_length) generated token sequence
        """
        self.eval()
        with torch.no_grad():
            if start_tokens is None:
                # Start with a random pitch
                current = torch.randint(1, 89, (1, 1), device=device)
            else:
                current = start_tokens.to(device)
            
            for _ in range(max_length - current.size(1)):
                # Use sliding window context to stay within pos encoding range
                ctx = current if current.size(1) <= 500 else current[:, -500:]
                logits = self.forward(ctx)
                next_token_logits = logits[:, -1, :] / temperature
                
                # Top-k filtering
                if top_k > 0:
                    values, _ = torch.topk(next_token_logits, top_k)
                    min_val = values[:, -1].unsqueeze(-1)
                    next_token_logits[next_token_logits < min_val] = float('-inf')
                
                # Sample from distribution
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                current = torch.cat([current, next_token], dim=1)
            
        return current


def transformer_loss(logits, targets):
    """
    Autoregressive cross-entropy loss:
    L_TR = -sum_{t=1}^{T} log p_theta(x_t | x_{<t})
    """
    # Shift: predict next token from current
    # logits: (batch, seq_len, vocab_size) -> (batch, seq_len-1, vocab_size)
    # targets: (batch, seq_len) -> (batch, seq_len-1)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = targets[:, 1:].contiguous()
    
    loss = nn.CrossEntropyLoss(ignore_index=0)(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_targets.view(-1)
    )
    return loss


def compute_perplexity(loss_value):
    """
    Perplexity = exp(L_TR / T)
    Lower perplexity = better model.
    """
    return math.exp(min(loss_value, 100))  # Clamp to avoid overflow


if __name__ == "__main__":
    model = MusicTransformer()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    x = torch.randint(0, VOCAB_SIZE, (4, TOKEN_SEQ_LENGTH))
    logits = model(x)
    print(f"Input: {x.shape}")
    print(f"Logits: {logits.shape}")
    
    loss = transformer_loss(logits, x)
    ppl = compute_perplexity(loss.item())
    print(f"Loss: {loss.item():.4f}")
    print(f"Perplexity: {ppl:.2f}")
    
    # Test generation
    generated = model.generate(max_length=50)
    print(f"Generated: {generated.shape}")
