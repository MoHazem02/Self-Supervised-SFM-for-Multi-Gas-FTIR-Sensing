"""Unit tests for preprocessing utilities."""
import unittest
import torch
import numpy as np
from pathlib import Path
import tempfile
import os

from src.data.preprocessing import SpectralNormalizer, transmittance_to_absorbance
from src.data.dataset import SpectraDataset
from src.data.split import create_group_split


class TestPreprocessing(unittest.TestCase):
    """Test preprocessing utilities."""

    def setUp(self):
        """Set up test fixtures."""
        self.data_dir = Path("Internship_Spectra_3M/data")
        self.file_paths = [self.data_dir / "spectra_0000.h5"]
        self.splits = create_group_split(self.data_dir, seed=42)
        self.train_groups = self.splits['train']

    def test_transmittance_to_absorbance_basic(self):
        """Test basic transmittance to absorbance conversion."""
        # Create a simple transmittance spectrum
        spectrum = torch.ones(257) * 0.1  # All 0.1 transmittance
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Convert to absorbance: A = -log10(0.1) = 1.0
        absorbance = transmittance_to_absorbance(spectrum, valid_mask)
        
        # Check shape and basic value
        self.assertEqual(absorbance.shape, (257,))
        self.assertTrue(torch.allclose(absorbance, torch.ones(257)))
        
    def test_transmittance_to_absorbance_clipping(self):
        """Test clipping of non-positive values."""
        spectrum = torch.tensor([0.0, -0.1, 0.5, 1.0, 2.0])  # Mix of problematic and normal values
        valid_mask = torch.ones(5, dtype=torch.bool)
        
        # Convert to absorbance with clipping
        absorbance = transmittance_to_absorbance(spectrum, valid_mask, clip_min=0.1)
        
        # Negative and zero values should be clipped to 0.1
        # A = -log10(0.1) = 1.0 for clipped values
        # A = -log10(0.5) = 0.301 for 0.5
        # A = -log10(1.0) = 0.0 for 1.0
        # A = -log10(2.0) = -0.301 for 2.0 (possible in some cases)
        self.assertEqual(absorbance.shape, (5,))
        
    def test_transmittance_to_absorbance_invalid_channels(self):
        """Test handling of invalid channels."""
        spectrum = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5])
        valid_mask = torch.tensor([True, False, True, False, True])  # Some invalid
        
        absorbance = transmittance_to_absorbance(spectrum, valid_mask)
        
        # Invalid channels should be zero
        expected = torch.tensor([0.3010, 0.0, 0.3010, 0.0, 0.3010])  # Approximate values
        self.assertTrue(torch.allclose(absorbance[valid_mask], expected[valid_mask], atol=1e-3))
        self.assertTrue(torch.all(absorbance[~valid_mask] == 0))
        
    def test_normalizer_initialization(self):
        """Test normalizer initialization."""
        normalizer = SpectralNormalizer(min_valid=50)
        self.assertEqual(normalizer.min_valid, 50)
        self.assertFalse(normalizer.fitted)
        
    def test_normalizer_fit_and_transform(self):
        """Test fitting and transforming with the normalizer."""
        # Create a simple mock dataset with consistent values for testing
        spectrum = torch.ones(257) * 0.5  # Constant spectrum
        valid_mask = torch.ones(257, dtype=torch.bool)
        
        # Mock a simple dataset behavior for testing
        class MockDataset:
            def __init__(self, spectrum, valid_mask):
                self.spectrum = spectrum
                self.valid_mask = valid_mask
                
            def __len__(self):
                return 10  # Simulate 10 samples
                
            def __getitem__(self, idx):
                return {
                    'spectrum': self.spectrum,
                    'valid_mask': self.valid_mask
                }
        
        mock_dataset = MockDataset(spectrum, valid_mask)
        normalizer = SpectralNormalizer(min_valid=5)
        
        # Fit the normalizer
        normalizer.fit(mock_dataset)
        self.assertTrue(normalizer.fitted)
        
        # Transform a spectrum
        transformed = normalizer.transform(spectrum, valid_mask)
        self.assertEqual(transformed.shape, (257,))
        
    def test_normalizer_save_load(self):
        """Test saving and loading the normalizer."""
        # Create and fit a simple normalizer
        normalizer = SpectralNormalizer()
        normalizer.mean = np.ones(257, dtype=np.float32) * 0.5
        normalizer.std = np.ones(257, dtype=np.float32) * 0.1
        normalizer.fitted = True
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as tmp:
            temp_path = tmp.name
            
        try:
            normalizer.save(temp_path)
            self.assertTrue(os.path.exists(temp_path))
            
            # Load and verify
            loaded_normalizer = SpectralNormalizer.load(temp_path)
            self.assertTrue(loaded_normalizer.fitted)
            np.testing.assert_array_equal(loaded_normalizer.mean, normalizer.mean)
            np.testing.assert_array_equal(loaded_normalizer.std, normalizer.std)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


if __name__ == '__main__':
    unittest.main()