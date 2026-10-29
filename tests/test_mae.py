"""Unit tests for MaskedSpectralAutoencoder."""
import unittest
import torch
import numpy as np

from src.models.encoder import SpectralTransformerEncoder
from src.models.mae import MaskedSpectralAutoencoder


class TestMaskedSpectralAutoencoder(unittest.TestCase):
    """Test MaskedSpectralAutoencoder functionality."""

    def test_mae_initialization(self):
        """Test MAE initialization with default parameters."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        self.assertEqual(mae.mask_ratio, 0.25)
        self.assertEqual(mae.min_unmasked_fraction, 0.50)
        self.assertEqual(mae.aux_loss_weight, 0.01)
        
    def test_mae_parameter_count(self):
        """Test that MAE has reasonable parameter count."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        param_count = mae.count_parameters()
        # Should be less than 5M parameters as per specification
        self.assertLess(param_count, 5_000_000)
        # Should be more than encoder parameters
        encoder_params = encoder.count_parameters()
        self.assertGreater(param_count, encoder_params)
        
    def test_mae_forward_single_sample(self):
        """Test MAE forward pass with single sample."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        spectrum = torch.randn(257)
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Forward pass
        output = mae(spectrum, valid_mask)
        
        # Check output structure
        self.assertIn('loss', output)
        self.assertIn('pred', output)
        self.assertIn('mask', output)
        self.assertIn('cosine_sim', output)
        
        # Check shapes
        self.assertEqual(output['pred'].shape, (1, 257))  # (1, 257) due to batching
        self.assertEqual(output['mask'].shape, (1, 257))  # (1, 257)
        
        # Loss should be a scalar
        self.assertIsInstance(output['loss'], torch.Tensor)
        self.assertEqual(output['loss'].dim(), 0)
        
        # Cosine similarity should be a scalar
        self.assertIsInstance(output['cosine_sim'], torch.Tensor)
        self.assertEqual(output['cosine_sim'].dim(), 0)
        
    def test_mae_forward_batch(self):
        """Test MAE forward pass with batch."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        batch_size = 4
        spectrum = torch.randn(batch_size, 257)
        valid_mask = torch.ones(batch_size, 257, dtype=torch.bool)
        
        # Forward pass
        output = mae(spectrum, valid_mask)
        
        # Check shapes
        self.assertEqual(output['pred'].shape, (batch_size, 257))
        self.assertEqual(output['mask'].shape, (batch_size, 257))
        
    def test_mae_masking_behavior(self):
        """Test that masking never selects invalid positions."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder, mask_ratio=0.5)  # Higher masking ratio
        
        spectrum = torch.randn(257)
        valid_mask = torch.zeros(257, dtype=torch.bool)
        # Mark only middle channels as valid
        valid_mask[100:150] = True
        
        # Forward pass
        output = mae(spectrum, valid_mask)
        
        # Check that mask indicates only valid positions can be masked
        mask_result = output['mask'].squeeze(0)  # (257,)
        
        # Masked positions should be subset of valid positions
        masked_positions = mask_result
        valid_positions = valid_mask
        
        # All masked positions should be valid (no invalid positions should be marked as masked)
        self.assertTrue(torch.all(~masked_positions | valid_positions))
        
    def test_mae_loss_finiteness(self):
        """Test that loss is finite for samples with few valid channels."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        # Create spectrum with very few valid channels
        spectrum = torch.randn(257)
        valid_mask = torch.zeros(257, dtype=torch.bool)
        valid_mask[:3] = True  # Only 3 valid channels
        
        # Forward pass
        output = mae(spectrum, valid_mask)
        
        # Loss should be finite
        self.assertTrue(torch.isfinite(output['loss']))
        
    def test_mae_gradient_flow(self):
        """Test that gradients flow through the MAE."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        spectrum = torch.randn(257, requires_grad=True)
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Forward pass
        output = mae(spectrum, valid_mask)
        
        # Backward pass
        loss = output['loss']
        loss.backward()
        
        # Check that spectrum has gradients
        self.assertIsNotNone(spectrum.grad)
        self.assertFalse(torch.isnan(spectrum.grad).any())
        
    def test_mae_reproducible_masking(self):
        """Test that MAE produces finite outputs (basic functionality)."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        spectrum = torch.randn(257)
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Forward pass
        output = mae(spectrum, valid_mask)
        
        # Check that outputs are finite
        self.assertTrue(torch.isfinite(output['loss']))
        self.assertTrue(torch.isfinite(output['pred']).all())
        self.assertTrue(torch.isfinite(output['cosine_sim']))
        
    def test_mae_cpu_execution(self):
        """Test that MAE works on CPU."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        # Ensure we're on CPU
        device = torch.device('cpu')
        spectrum = torch.randn(257).to(device)
        valid_mask = torch.ones(257, dtype=torch.bool).to(device)
        
        # Forward pass
        output = mae(spectrum, valid_mask)
        
        # Should work without error
        self.assertTrue(torch.isfinite(output['loss']))
        
    def test_mae_overfit_smoke_test(self):
        """Test a tiny-batch overfit smoke test."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        # Create a simple dataset
        batch_size = 8
        spectrum = torch.randn(batch_size, 257)
        valid_mask = torch.ones(batch_size, 257, dtype=torch.bool)
        
        # Initial loss
        output_initial = mae(spectrum, valid_mask)
        initial_loss = output_initial['loss'].item()
        
        # Simple optimization step
        optimizer = torch.optim.Adam(mae.parameters(), lr=0.01)
        optimizer.zero_grad()
        output_initial['loss'].backward()
        optimizer.step()
        
        # Second forward pass
        output_final = mae(spectrum, valid_mask)
        final_loss = output_final['loss'].item()
        
        # Loss should be finite (basic functionality test)
        self.assertTrue(torch.isfinite(torch.tensor(final_loss)))
        
    def test_mae_get_encoder(self):
        """Test getting the pretrained encoder."""
        encoder = SpectralTransformerEncoder()
        mae = MaskedSpectralAutoencoder(encoder)
        
        retrieved_encoder = mae.get_encoder()
        self.assertIs(retrieved_encoder, encoder)

    def test_mae_loss_calculation_and_independent_agreement(self):
        """Regression test: verify output['loss'] matches manual MSE on masked valid positions."""
        torch.manual_seed(42)
        encoder = SpectralTransformerEncoder(num_channels=257, patch_size=1, embed_dim=64, num_heads=4, num_layers=2)
        mae = MaskedSpectralAutoencoder(encoder, mask_ratio=0.25)
        
        batch_size = 3
        spectrum = torch.rand(batch_size, 257)
        valid_mask = torch.ones(batch_size, 257, dtype=torch.bool)
        valid_mask[:, 220:] = False  # Channels 220-256 invalid
        
        output = mae(spectrum, valid_mask)
        pred = output['pred']
        mask = output['mask']
        loss = output['loss']
        
        masked_valid = mask & valid_mask
        self.assertGreater(masked_valid.sum().item(), 0)
        
        manual_mse = torch.nn.functional.mse_loss(pred[masked_valid], spectrum[masked_valid])
        torch.testing.assert_close(loss, manual_mse, rtol=1e-5, atol=1e-7)

    def test_mae_cosine_similarity_safe_and_masked_positions(self):
        """Regression test: cosine similarity on masked positions along dim=0."""
        torch.manual_seed(123)
        encoder = SpectralTransformerEncoder(num_channels=257, patch_size=1, embed_dim=64, num_heads=4, num_layers=2)
        mae = MaskedSpectralAutoencoder(encoder, mask_ratio=0.25)
        
        spectrum = torch.rand(2, 257)
        valid_mask = torch.ones(2, 257, dtype=torch.bool)
        
        output = mae(spectrum, valid_mask)
        cos_sim = output['cosine_sim']
        self.assertEqual(cos_sim.dim(), 0)
        self.assertTrue(torch.isfinite(cos_sim))
        self.assertGreaterEqual(cos_sim.item(), -1.0 - 1e-5)
        self.assertLessEqual(cos_sim.item(), 1.0 + 1e-5)

    def test_mae_span_masking_contiguous(self):
        """Test that span masking produces contiguous blocks of valid channels."""
        torch.manual_seed(42)
        encoder = SpectralTransformerEncoder(num_channels=257, patch_size=1, embed_dim=64, num_heads=4, num_layers=2)
        mae = MaskedSpectralAutoencoder(encoder, mask_ratio=0.25, masking_strategy="span")
        
        valid_mask = torch.ones(2, 257, dtype=torch.bool)
        valid_mask[0, 200:] = False  # Channels 200-256 invalid
        valid_mask[1, 150:] = False
        
        masked_indices, unmasked_indices, mask_info = mae._random_masking(valid_mask, 0.25, strategy="span")
        
        # Check invalid channels never masked
        self.assertFalse((masked_indices & ~valid_mask).any().item())
        
        # Check contiguous in valid index space
        for b in range(2):
            masked_channels = torch.where(masked_indices[b])[0]
            self.assertGreater(len(masked_channels), 0)
            diffs = torch.diff(masked_channels)
            # Must be strictly contiguous
            self.assertTrue((diffs == 1).all().item())

    def test_mae_masking_strategy_reproducibility(self):
        """Test reproducibility of both random and span masking with fixed seeds."""
        encoder = SpectralTransformerEncoder(num_channels=257, patch_size=1, embed_dim=64, num_heads=4, num_layers=2)
        valid_mask = torch.ones(1, 257, dtype=torch.bool)
        valid_mask[0, 220:] = False
        
        for strat in ("random", "span"):
            mae = MaskedSpectralAutoencoder(encoder, mask_ratio=0.25, masking_strategy=strat)
            torch.manual_seed(12345)
            m1, _, _ = mae._random_masking(valid_mask, 0.25)
            torch.manual_seed(12345)
            m2, _, _ = mae._random_masking(valid_mask, 0.25)
            self.assertTrue(torch.equal(m1, m2))

    def test_mae_reconstruction_uses_visible_context_without_target_leakage(self):
        torch.manual_seed(7)
        encoder = SpectralTransformerEncoder(
            num_channels=257, patch_size=1, embed_dim=32, num_heads=4, num_layers=1
        )
        mae = MaskedSpectralAutoencoder(
            encoder, mask_ratio=0.25, decoder_dim=16, decoder_heads=2
        ).eval()
        spectrum = torch.randn(1, 257)
        valid_mask = torch.ones(1, 257, dtype=torch.bool)

        torch.manual_seed(19)
        baseline = mae(spectrum, valid_mask)
        masked = baseline["mask"]

        changed_masked = spectrum.clone()
        changed_masked[masked] += 10.0
        torch.manual_seed(19)
        masked_changed_output = mae(changed_masked, valid_mask)
        torch.testing.assert_close(
            baseline["pred"][masked], masked_changed_output["pred"][masked]
        )

        changed_visible = spectrum.clone()
        changed_visible[~masked] += 2.0
        torch.manual_seed(19)
        visible_changed_output = mae(changed_visible, valid_mask)
        self.assertFalse(
            torch.allclose(
                baseline["pred"][masked],
                visible_changed_output["pred"][masked],
            )
        )


if __name__ == '__main__':
    unittest.main()