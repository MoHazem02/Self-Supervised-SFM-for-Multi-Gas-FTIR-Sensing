"""Unit tests for SpectralTransformerEncoder."""
import unittest
import torch
import numpy as np

from src.models.encoder import SpectralTransformerEncoder


class TestSpectralTransformerEncoder(unittest.TestCase):
    """Test SpectralTransformerEncoder functionality."""

    def test_encoder_initialization(self):
        """Test encoder initialization with default parameters."""
        encoder = SpectralTransformerEncoder()
        self.assertEqual(encoder.num_channels, 257)
        self.assertEqual(encoder.patch_size, 1)
        self.assertEqual(encoder.embed_dim, 128)
        self.assertEqual(encoder.num_heads, 4)
        self.assertEqual(encoder.num_layers, 4)
        self.assertEqual(encoder.ffn_dim, 512)
        self.assertEqual(encoder.num_tokens, 257)  # 257 // 1 = 257
        self.assertEqual(encoder.output_dim, 128)
        
    def test_encoder_parameter_count(self):
        """Test that encoder has reasonable parameter count."""
        encoder = SpectralTransformerEncoder()
        param_count = encoder.count_parameters()
        # Should be less than 5M parameters as per specification
        self.assertLess(param_count, 5_000_000)
        # Should be more than 100K parameters for a meaningful model
        self.assertGreater(param_count, 100_000)
        
    def test_encoder_forward_single_sample(self):
        """Test encoder forward pass with single sample."""
        encoder = SpectralTransformerEncoder()
        spectrum = torch.randn(257)
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Forward pass
        embeddings = encoder(spectrum, valid_mask)
        
        # Check output shape
        self.assertEqual(embeddings.shape, (257, 128))  # (num_tokens, embed_dim)
        
    def test_encoder_forward_batch(self):
        """Test encoder forward pass with batch."""
        encoder = SpectralTransformerEncoder()
        batch_size = 4
        spectrum = torch.randn(batch_size, 257)
        valid_mask = torch.ones(batch_size, 257, dtype=torch.bool)
        
        # Forward pass
        embeddings = encoder(spectrum, valid_mask)
        
        # Check output shape
        self.assertEqual(embeddings.shape, (batch_size, 257, 128))  # (B, num_tokens, embed_dim)
        
    def test_encoder_with_invalid_channels(self):
        """Test encoder handling of invalid channels."""
        encoder = SpectralTransformerEncoder()
        spectrum = torch.randn(257)
        valid_mask = torch.zeros(257, dtype=torch.bool)
        # Mark only first 10 channels as valid
        valid_mask[:10] = True
        
        # Forward pass
        embeddings = encoder(spectrum, valid_mask)
        
        # Should still produce embeddings for all tokens, but some will be based on zeros
        self.assertEqual(embeddings.shape, (257, 128))
        
    def test_encoder_pool_single_sample(self):
        """Test encoder pooling with single sample."""
        encoder = SpectralTransformerEncoder()
        spectrum = torch.randn(257)
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Get embeddings
        embeddings = encoder(spectrum, valid_mask)
        
        # Pool embeddings
        pooled = encoder.pool(embeddings, valid_mask)
        
        # Check output shape
        self.assertEqual(pooled.shape, (128,))  # (embed_dim,)
        
    def test_encoder_pool_batch(self):
        """Test encoder pooling with batch."""
        encoder = SpectralTransformerEncoder()
        batch_size = 4
        spectrum = torch.randn(batch_size, 257)
        valid_mask = torch.ones(batch_size, 257, dtype=torch.bool)
        
        # Get embeddings
        embeddings = encoder(spectrum, valid_mask)
        
        # Pool embeddings
        pooled = encoder.pool(embeddings, valid_mask)
        
        # Check output shape
        self.assertEqual(pooled.shape, (batch_size, 128))  # (B, embed_dim)
        
    def test_encoder_pool_partial_valid(self):
        """Test encoder pooling with partially valid channels."""
        encoder = SpectralTransformerEncoder()
        batch_size = 2
        spectrum = torch.randn(batch_size, 257)
        valid_mask = torch.zeros(batch_size, 257, dtype=torch.bool)
        # Mark different numbers of channels as valid for each sample
        valid_mask[0, :50] = True  # First 50 channels valid
        valid_mask[1, :100] = True  # First 100 channels valid
        
        # Get embeddings
        embeddings = encoder(spectrum, valid_mask)
        
        # Pool embeddings
        pooled = encoder.pool(embeddings, valid_mask)
        
        # Check output shape
        self.assertEqual(pooled.shape, (batch_size, 128))  # (B, embed_dim)
        # Check that pooling worked (no NaN values)
        self.assertFalse(torch.isnan(pooled).any())
        
    def test_encoder_different_patch_sizes(self):
        """Test encoder with different patch sizes."""
        # Test with patch_size=1 (should work with 257 channels)
        encoder_p1 = SpectralTransformerEncoder(patch_size=1)
        self.assertEqual(encoder_p1.num_tokens, 257)
        
        spectrum = torch.randn(257)
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        embeddings = encoder_p1(spectrum, valid_mask)
        self.assertEqual(embeddings.shape, (257, 128))  # (num_tokens, embed_dim)
        
    def test_encoder_gradient_flow(self):
        """Test that gradients flow through the encoder."""
        encoder = SpectralTransformerEncoder()
        spectrum = torch.randn(257, requires_grad=True)
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Forward pass
        embeddings = encoder(spectrum, valid_mask)
        
        # Check that gradients can flow
        loss = embeddings.sum()
        loss.backward()
        
        # Check that spectrum has gradients
        self.assertIsNotNone(spectrum.grad)
        self.assertFalse(torch.isnan(spectrum.grad).any())


if __name__ == '__main__':
    unittest.main()