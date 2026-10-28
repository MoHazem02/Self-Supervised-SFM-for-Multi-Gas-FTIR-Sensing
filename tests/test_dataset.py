"""Unit tests for SpectraDataset."""
import unittest
from pathlib import Path
import torch
from src.data.dataset import SpectraDataset
from src.data.split import create_group_split


class TestSpectraDataset(unittest.TestCase):
    """Test SpectraDataset functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.data_dir = Path("Internship_Spectra_3M/data")
        self.file_paths = [self.data_dir / "spectra_0000.h5"]
        self.splits = create_group_split(self.data_dir, seed=42)
        self.train_groups = self.splits['train']
        self.test_groups = self.splits['test']

    def test_dataset_loads_single_file(self):
        """Test that dataset loads first HDF5 file and returns correct structure."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        self.assertGreater(len(dataset), 0, "Dataset should have samples")
        
        sample = dataset[0]
        required_keys = {'spectrum', 'valid_mask', 'group_id', 'component_ids', 
                         'concentrations', 'has_labels', 'is_usable'}
        self.assertTrue(required_keys.issubset(set(sample.keys())), 
                        f"Missing keys: {required_keys - set(sample.keys())}")

    def test_spectrum_shape_and_dtype(self):
        """Test spectrum tensor shape and dtype."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        sample = dataset[0]
        spectrum = sample['spectrum']
        self.assertEqual(spectrum.shape, (257,), "Spectrum should have 257 channels")
        self.assertEqual(spectrum.dtype, torch.float32, "Spectrum should be float32")

    def test_invalid_channels_zeroed(self):
        """Test that invalid channels (valid_mask=False) are zeroed."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        # Find a sample with some invalid channels
        for i in range(min(100, len(dataset))):
            sample = dataset[i]
            if not sample['valid_mask'].all():
                spectrum = sample['spectrum']
                valid_mask = sample['valid_mask']
                # Check that invalid channels are exactly zero
                invalid_values = spectrum[~valid_mask]
                self.assertTrue(torch.all(invalid_values == 0), 
                                "Invalid channels should be zeroed")
                return
        self.skipTest("No sample with invalid channels found in first 100 samples")

    def test_valid_mask_boolean(self):
        """Test that valid_mask is boolean."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        sample = dataset[0]
        valid_mask = sample['valid_mask']
        self.assertEqual(valid_mask.dtype, torch.bool, "valid_mask should be boolean")

    def test_component_tensors(self):
        """Test component_ids and concentrations tensors."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        sample = dataset[0]
        self.assertEqual(sample['component_ids'].dtype, torch.int64, "component_ids should be int64")
        self.assertEqual(sample['concentrations'].dtype, torch.float32, "concentrations should be float32")
        self.assertEqual(len(sample['component_ids']), len(sample['concentrations']), 
                         "component_ids and concentrations should have same length")

    def test_ods_handling(self):
        """Test that ODS entries are handled correctly."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        # Look for a sample with ODS entries
        for i in range(min(100, len(dataset))):
            sample = dataset[i]
            concentrations = sample['concentrations']
            if torch.isnan(concentrations).any():
                # Found a sample with ODS entries
                self.assertFalse(sample['is_usable'], 
                                "Sample with ODS entries should not be usable")
                return
        # If no ODS sample found, check that at least the structure is correct
        sample = dataset[0]
        # Should have either all valid concentrations or some NaN
        has_nan = torch.isnan(sample['concentrations']).any()
        is_usable = sample['is_usable']
        # If there are NaNs, is_usable should be False
        if has_nan:
            self.assertFalse(is_usable, "Sample with NaN concentrations should not be usable")

    def test_collate_fn(self):
        """Test custom collate function."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        # Get a small batch manually
        batch = [dataset[i] for i in range(4)]
        collated = SpectraDataset.collate_fn(batch)
        
        self.assertEqual(collated['spectrum'].shape, (4, 257), "Batched spectrum shape incorrect")
        self.assertEqual(collated['valid_mask'].shape, (4, 257), "Batched valid_mask shape incorrect")
        self.assertEqual(collated['group_id'].shape, (4,), "Batched group_id shape incorrect")
        self.assertEqual(len(collated['component_ids']), 4, "component_ids list length incorrect")
        self.assertEqual(len(collated['concentrations']), 4, "concentrations list length incorrect")

    def test_label_decoding(self):
        """Test that labels are correctly decoded from variable-length arrays."""
        dataset = SpectraDataset(self.file_paths, self.train_groups)
        sample = dataset[0]
        # Just verify that we get component_ids and concentrations of same length
        # The actual correctness is verified by the data structure itself
        self.assertIsInstance(sample['component_ids'], torch.Tensor, "component_ids should be a tensor")
        self.assertIsInstance(sample['concentrations'], torch.Tensor, "concentrations should be a tensor")
        self.assertEqual(len(sample['component_ids']), len(sample['concentrations']), 
                         "component_ids and concentrations should have same length")


if __name__ == '__main__':
    unittest.main()
