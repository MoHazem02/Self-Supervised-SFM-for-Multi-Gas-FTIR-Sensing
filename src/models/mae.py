"""Masked autoencoder for self-supervised spectral pretraining."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional


class MaskedSpectralAutoencoder(nn.Module):
    """Masked autoencoder for self-supervised spectral pretraining.
    
    Masks a fraction of valid tokens, encodes unmasked tokens, then uses a
    lightweight decoder to reconstruct the original values at masked positions.
    
    Args:
        encoder: SpectralTransformerEncoder instance.
        mask_ratio: Fraction of valid channels to mask (0.0–1.0).
        min_unmasked_fraction: Minimum fraction of valid channels to keep unmasked.
        masking_strategy: "random" (point masking) or "span" (contiguous span masking).
        decoder_layers: Number of decoder layers.
        decoder_dim: Decoder hidden dimension.
        decoder_heads: Not used in this simplified decoder.
        aux_loss_weight: Weight for optional unmasked reconstruction regularization.
    """
    
    def __init__(
        self,
        encoder: 'SpectralTransformerEncoder',
        mask_ratio: float = 0.25,
        min_unmasked_fraction: float = 0.50,
        masking_strategy: str = "random",
        decoder_layers: int = 1,
        decoder_dim: int = 64,
        decoder_heads: int = 2,
        aux_loss_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.min_unmasked_fraction = min_unmasked_fraction
        if masking_strategy not in ("random", "span"):
            raise ValueError(f"masking_strategy must be 'random' or 'span', got '{masking_strategy}'")
        self.masking_strategy = masking_strategy
        self.aux_loss_weight = aux_loss_weight
        
        # Store encoder properties
        self.num_channels = encoder.num_channels
        self.patch_size = encoder.patch_size
        self.embed_dim = encoder.embed_dim
        self.num_tokens = encoder.num_tokens
        
        # Lightweight decoder
        # Projection from encoder dim to decoder dim
        self.decoder_embed = nn.Linear(self.embed_dim, decoder_dim)
        
        # Learnable mask token for decoder
        self.mask_token = nn.Parameter(torch.randn(decoder_dim))
        
        # Decoder positional encoding (same as encoder)
        self.decoder_pos_encoding = nn.Parameter(torch.randn(self.num_tokens, decoder_dim))
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=decoder_heads,
            dim_feedforward=decoder_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder_layers = (
            nn.TransformerEncoder(decoder_layer, num_layers=decoder_layers)
            if decoder_layers > 0
            else nn.Identity()
        )
        
        # Output projection to reconstruct patch values
        self.decoder_pred = nn.Linear(decoder_dim, self.patch_size)
        
    def _random_masking(
        self, 
        valid_mask: torch.Tensor,  # (B, 257) or (257,)
        mask_ratio: float,
        strategy: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Mask valid tokens using random point or contiguous span strategy.
        
        Args:
            valid_mask: Boolean tensor indicating valid channels (B, 257) or (257,)
            mask_ratio: Fraction of valid tokens to mask
            strategy: "random" or "span". If None, uses self.masking_strategy
            
        Returns:
            masked_indices: Boolean tensor indicating which positions are masked (B, num_tokens)
            unmasked_indices: Boolean tensor indicating which positions are unmasked (B, num_tokens)
            mask_info: Dictionary with masking statistics
        """
        if strategy is None:
            strategy = self.masking_strategy

        # Handle both batched and single sample inputs
        if valid_mask.dim() == 1:
            valid_mask = valid_mask.unsqueeze(0)  # (1, 257)
            
        batch_size = valid_mask.shape[0]
        
        # Convert valid_mask to token-level validity
        if self.patch_size == 1:
            valid_tokens = valid_mask.view(batch_size, self.num_tokens)  # (B, T)
        else:
            valid_patches = valid_mask.view(batch_size, self.num_tokens, self.patch_size)
            valid_tokens = valid_patches.all(dim=2)  # (B, T)
        
        masked_indices = torch.zeros_like(valid_tokens, dtype=torch.bool)  # (B, T)
        unmasked_indices = torch.zeros_like(valid_tokens, dtype=torch.bool)  # (B, T)
        
        # For each sample in the batch
        for i in range(batch_size):
            # Get valid token indices for this sample
            valid_token_indices = torch.where(valid_tokens[i])[0]
            num_valid_tokens = len(valid_token_indices)
            
            if num_valid_tokens == 0:
                continue
                
            # Calculate number of tokens to mask
            num_to_mask = max(1, int(mask_ratio * num_valid_tokens))
            min_unmasked_count = int(self.min_unmasked_fraction * num_valid_tokens)
            max_allowed_masked = num_valid_tokens - min_unmasked_count
            num_to_mask = min(num_to_mask, max_allowed_masked)
            
            if num_to_mask <= 0:
                unmasked_indices[i, valid_token_indices] = True
                continue
                
            if num_to_mask >= num_valid_tokens:
                if num_valid_tokens > 1:
                    unmasked_idx = valid_token_indices[0]
                    masked_indices[i, valid_token_indices] = True
                    masked_indices[i, unmasked_idx] = False
                    unmasked_indices[i, unmasked_idx] = True
                else:
                    unmasked_indices[i, valid_token_indices] = True
                continue
                
            if strategy == "span":
                # Contiguous span masking along valid channels
                max_start = num_valid_tokens - num_to_mask
                start_pos = torch.randint(0, max_start + 1, (1,)).item()
                masked_token_indices = valid_token_indices[start_pos : start_pos + num_to_mask]
            else:
                # Random point masking
                shuffled_indices = valid_token_indices[torch.randperm(num_valid_tokens)]
                masked_token_indices = shuffled_indices[:num_to_mask]
                
            masked_indices[i, masked_token_indices] = True
            unmasked_indices[i, valid_token_indices] = True
            unmasked_indices[i, masked_token_indices] = False
        
        mask_info = {
            'num_masked_per_sample': masked_indices.sum(dim=1),  # (B,)
            'num_valid_per_sample': valid_tokens.sum(dim=1),      # (B,)
        }
        
        return masked_indices, unmasked_indices, mask_info
    
    def forward(
        self,
        spectrum: torch.Tensor,      # (B, 257) or (257,)
        valid_mask: torch.Tensor,     # (B, 257) or (257,)
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with random masking.
        
        Returns:
            {
                'loss':       Tensor[],        # scalar, MSE on masked ∩ valid channels
                'pred':       Tensor[B, 257],  # reconstructed spectrum (all channels)
                'mask':       Tensor[B, 257],  # bool, True = channel was masked
                'cosine_sim': Tensor[],        # scalar, cosine similarity on masked positions
            }
        """
        # Handle both batched and single sample inputs
        if spectrum.dim() == 1:
            spectrum = spectrum.unsqueeze(0)  # (1, 257)
            valid_mask = valid_mask.unsqueeze(0)  # (1, 257)
            
        batch_size = spectrum.shape[0]
        
        # Apply random masking
        masked_indices, unmasked_indices, mask_info = self._random_masking(valid_mask, self.mask_ratio)
        
        # Convert spectrum to patches for encoder input
        if self.patch_size == 1:
            spectrum_patches = spectrum.unsqueeze(-1)  # (B, 257, 1)
        else:
            spectrum_patches = spectrum.view(batch_size, self.num_tokens, self.patch_size)
        
        if self.patch_size == 1:
            masked_input_positions = masked_indices
        else:
            masked_input_positions = masked_indices.unsqueeze(-1).expand(
                -1, -1, self.patch_size
            ).reshape(batch_size, self.num_channels)

        # Keep valid masked positions as context tokens, but do not expose their targets.
        visible_spectrum = spectrum.masked_fill(masked_input_positions, 0.0)
        encoded_tokens = self.encoder(visible_spectrum, valid_mask)  # (B, T, embed_dim)
        
        # Apply decoder embedding
        decoder_tokens = self.decoder_embed(encoded_tokens)  # (B, T, decoder_dim)
        
        # Prepare mask tokens for masked positions
        mask_tokens_expanded = self.mask_token.unsqueeze(0).unsqueeze(0).expand(
            batch_size, self.num_tokens, -1)  # (B, T, decoder_dim)
        
        # Combine unmasked decoder tokens with mask tokens
        # Where unmasked_indices is True, use decoder_tokens; otherwise use mask_tokens
        combined_tokens = torch.where(
            unmasked_indices.unsqueeze(-1), 
            decoder_tokens, 
            mask_tokens_expanded
        )
        
        # Add decoder positional encoding to all token positions (both visible and masked)
        combined_tokens = combined_tokens + self.decoder_pos_encoding.unsqueeze(0)
        
        # Apply decoder layers
        if self.patch_size == 1:
            valid_tokens = valid_mask
        else:
            valid_tokens = valid_mask.view(batch_size, self.num_tokens, self.patch_size).all(dim=2)
        if isinstance(self.decoder_layers, nn.TransformerEncoder):
            decoded_tokens = self.decoder_layers(
                combined_tokens,
                src_key_padding_mask=~valid_tokens,
            )
        else:
            decoded_tokens = self.decoder_layers(combined_tokens)
        
        # Project to reconstruct patch values
        reconstructed_patches = self.decoder_pred(decoded_tokens)  # (B, T, patch_size)
        
        # Convert patches back to full spectrum shape
        if self.patch_size == 1:
            reconstructed_spectrum = reconstructed_patches.squeeze(-1)  # (B, 257)
        else:
            reconstructed_spectrum = reconstructed_patches.view(batch_size, self.num_channels)  # (B, 257)
        
        # Apply valid mask to ensure invalid channels remain zero
        reconstructed_spectrum = reconstructed_spectrum * valid_mask.float()
        
        # Check finite outputs for diagnostic safety
        if not torch.isfinite(reconstructed_spectrum).all():
            raise RuntimeError("MaskedSpectralAutoencoder produced non-finite values in reconstructed_spectrum")
        
        # Compute loss only on masked valid positions
        # First, we need to determine which positions in the original spectrum are masked
        if self.patch_size == 1:
            masked_positions = masked_indices  # (B, 257)
        else:
            # Expand masked_indices to full channel resolution
            masked_positions = masked_indices.unsqueeze(-1).expand(-1, -1, self.patch_size)
            masked_positions = masked_positions.reshape(batch_size, self.num_channels)  # (B, 257)
        
        # Intersection of masked positions and valid positions
        masked_valid_positions = masked_positions & valid_mask  # (B, 257)
        
        # Compute MSE loss on masked valid positions
        reconstruction_loss = F.mse_loss(
            reconstructed_spectrum[masked_valid_positions], 
            spectrum[masked_valid_positions],
            reduction='none'
        )
        
        # Take mean over all masked valid positions across batch
        if masked_valid_positions.sum() > 0:
            loss = reconstruction_loss.mean()
        else:
            loss = torch.tensor(0.0, device=spectrum.device)
        
        # Compute auxiliary loss on unmasked valid positions (optional regularization)
        unmasked_valid_positions = unmasked_indices & valid_mask if self.patch_size == 1 else None
        # For simplicity, we'll skip this for now
        
        # Compute cosine similarity on masked positions
        if masked_valid_positions.sum() > 0:
            pred_flat = reconstructed_spectrum[masked_valid_positions]
            true_flat = spectrum[masked_valid_positions]
            cosine_sim = F.cosine_similarity(pred_flat, true_flat, dim=0, eps=1e-8)
        else:
            cosine_sim = torch.tensor(1.0, device=spectrum.device)
        
        return {
            'loss': loss,
            'pred': reconstructed_spectrum,
            'mask': masked_positions,  # Note: this represents masked token positions, not individual channels if patch_size > 1
            'cosine_sim': cosine_sim,
        }
    
    def get_encoder(self) -> 'SpectralTransformerEncoder':
        """Extract the pretrained encoder (for downstream use)."""
        return self.encoder
    
    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Example usage:
# encoder = SpectralTransformerEncoder()
# mae = MaskedSpectralAutoencoder(encoder)
# output = mae(spectrum, valid_mask)
# loss = output['loss']
# pred_spectrum = output['pred']