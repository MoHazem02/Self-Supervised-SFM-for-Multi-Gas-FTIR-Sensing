"""1D Transformer encoder for spectral data."""
import torch
import torch.nn as nn
import math
from typing import Optional


class SpectralTransformerEncoder(nn.Module):
    """1D Transformer encoder for spectral data.
    
    Tokenizes the 257-channel spectrum into T = num_channels // patch_size tokens.
    Each token is linearly projected to embed_dim, added to learnable positional embeddings,
    and processed through L Transformer encoder layers with causal-free self-attention.
    Invalid tokens (from invalid channels) are masked in attention.
    
    Args:
        num_channels: Number of spectral channels (257).
        patch_size: Channels per token (1 = channel-level).
        embed_dim: Token embedding dimension.
        num_heads: Multi-head attention heads.
        num_layers: Number of Transformer encoder layers.
        ffn_dim: Feed-forward hidden dimension.
        dropout: Dropout rate.
        activation: Activation function ("gelu" or "relu").
    """
    
    def __init__(
        self,
        num_channels: int = 257,
        patch_size: int = 1,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ffn_dim = ffn_dim
        
        # Calculate number of tokens
        self.num_tokens = num_channels // patch_size
        if num_channels % patch_size != 0:
            raise ValueError(f"num_channels ({num_channels}) must be divisible by patch_size ({patch_size})")
        
        # Patch embedding: linear projection from patch_size channels to embed_dim
        self.patch_embedding = nn.Linear(patch_size, embed_dim)
        
        # Learnable positional embeddings
        self.positional_encoding = nn.Parameter(torch.randn(self.num_tokens, embed_dim))
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output normalization
        self.norm = nn.LayerNorm(embed_dim)
        
    @property
    def output_dim(self) -> int:
        """Output embedding dimension per token."""
        return self.embed_dim
    
    def forward(
        self,
        spectrum: torch.Tensor,      # (B, 257) or (257,)
        valid_mask: torch.Tensor,     # (B, 257) or (257,)
    ) -> torch.Tensor:
        """Encode spectrum into token embeddings.
        Input:  (B, 257), (B, 257) or (257,), (257,)
        Output: (B, num_tokens, embed_dim) or (num_tokens, embed_dim)
        """
        # Handle both batched and single sample inputs
        if spectrum.dim() == 1:
            spectrum = spectrum.unsqueeze(0)  # (1, 257)
            valid_mask = valid_mask.unsqueeze(0)  # (1, 257)
            batched_input = False
        else:
            batched_input = True
            
        batch_size = spectrum.shape[0]
        
        # Reshape spectrum into patches: (B, 257) -> (B, num_tokens, patch_size)
        # For patch_size=1, this is just (B, 257, 1)
        spectrum_patches = spectrum.view(batch_size, self.num_tokens, self.patch_size)
        
        # Apply patch embedding: (B, num_tokens, patch_size) -> (B, num_tokens, embed_dim)
        embeddings = self.patch_embedding(spectrum_patches)
        
        # Add positional encoding
        embeddings = embeddings + self.positional_encoding.unsqueeze(0)  # (1, num_tokens, embed_dim)
        
        # Create attention mask for valid tokens
        # Reshape valid_mask to match token structure
        if self.patch_size == 1:
            # For channel-level tokens, valid_mask directly corresponds to tokens
            valid_tokens = valid_mask.view(batch_size, self.num_tokens)  # (B, num_tokens)
        else:
            # For patch-level tokens, a patch is valid if all channels in it are valid
            valid_patches = valid_mask.view(batch_size, self.num_tokens, self.patch_size)
            valid_tokens = valid_patches.all(dim=2)  # (B, num_tokens)
        
        # Convert boolean mask to float mask for transformer (False -> -inf, True -> 0)
        # Note: Transformer uses additive mask where -inf means "don't attend"
        attention_mask = torch.zeros_like(valid_tokens, dtype=torch.float)
        attention_mask[~valid_tokens] = float('-inf')  # Mask out invalid tokens
        
        # Apply transformer encoder
        # Transformer expects (seq_len, batch, feature) but we use batch_first=True
        encoded = self.transformer_encoder(embeddings, src_key_padding_mask=~valid_tokens)
        
        # Apply final normalization
        encoded = self.norm(encoded)
        
        # Return in appropriate shape
        if batched_input:
            return encoded  # (B, num_tokens, embed_dim)
        else:
            return encoded.squeeze(0)  # (num_tokens, embed_dim)
    
    def pool(
        self,
        token_embeddings: torch.Tensor,  # (B, T, D) or (T, D)
        valid_mask: torch.Tensor,         # (B, 257) or (257,)
    ) -> torch.Tensor:
        """Mean-pool over valid tokens only.
        Input:  (B, T, D), (B, 257) or (T, D), (257,)
        Output: (B, D) or (D,)
        """
        # Handle both batched and single sample inputs
        if token_embeddings.dim() == 2:
            token_embeddings = token_embeddings.unsqueeze(0)  # (1, T, D)
            valid_mask = valid_mask.unsqueeze(0)  # (1, 257)
            batched_input = False
        else:
            batched_input = True
            
        batch_size = token_embeddings.shape[0]
        
        # Determine which tokens are valid
        if self.patch_size == 1:
            valid_tokens = valid_mask.view(batch_size, self.num_tokens)  # (B, T)
        else:
            valid_patches = valid_mask.view(batch_size, self.num_tokens, self.patch_size)
            valid_tokens = valid_patches.all(dim=2)  # (B, T)
        
        # Expand valid_tokens to match embedding dimensions for masking
        # (B, T) -> (B, T, D) by repeating along the last dimension
        valid_expanded = valid_tokens.unsqueeze(-1).expand_as(token_embeddings)
        
        # Zero out invalid token embeddings
        masked_embeddings = token_embeddings * valid_expanded.float()
        
        # Sum valid embeddings and count valid tokens per sample
        sum_embeddings = masked_embeddings.sum(dim=1)  # (B, D)
        count_valid = valid_tokens.sum(dim=1, keepdim=True).float()  # (B, 1)
        
        # Avoid division by zero
        count_valid = torch.clamp(count_valid, min=1.0)
        
        # Compute mean pooling
        pooled = sum_embeddings / count_valid  # (B, D)
        
        # Return in appropriate shape
        if batched_input:
            return pooled  # (B, D)
        else:
            return pooled.squeeze(0)  # (D,)
    
    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Example usage:
# encoder = SpectralTransformerEncoder(num_channels=257, patch_size=1, embed_dim=128)
# embeddings = encoder(spectrum, valid_mask)  # (B, 257, 128)
# pooled_features = encoder.pool(embeddings, valid_mask)  # (B, 128)