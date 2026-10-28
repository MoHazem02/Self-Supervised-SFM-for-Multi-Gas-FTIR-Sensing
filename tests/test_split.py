"""Unit tests for group splitting utilities."""
import unittest
from pathlib import Path
from src.data.split import create_group_split, sample_labeled_subset


class TestSplit(unittest.TestCase):
    """Test group splitting and sampling functions."""

    def setUp(self):
        """Set up test fixtures."""
        self.data_dir = Path("Internship_Spectra_3M/data")
        self.total_groups = 1_000_000

    def test_create_group_split_disjoint(self):
        """Test that splits are disjoint."""
        splits = create_group_split(self.data_dir, seed=42)
        train = splits['train']
        val = splits['val']
        test = splits['test']
        
        self.assertEqual(len(train & val), 0, "Train and val should be disjoint")
        self.assertEqual(len(train & test), 0, "Train and test should be disjoint")
        self.assertEqual(len(val & test), 0, "Val and test should be disjoint")

    def test_create_group_split_exhaustive(self):
        """Test that splits are exhaustive."""
        splits = create_group_split(self.data_dir, seed=42)
        train = splits['train']
        val = splits['val']
        test = splits['test']
        
        all_groups = train | val | test
        expected_groups = set(range(self.total_groups))
        self.assertEqual(all_groups, expected_groups, "All groups should be accounted for")

    def test_create_group_split_deterministic(self):
        """Test that splits are deterministic."""
        splits1 = create_group_split(self.data_dir, seed=42)
        splits2 = create_group_split(self.data_dir, seed=42)
        
        self.assertEqual(splits1['train'], splits2['train'], "Train splits should be identical")
        self.assertEqual(splits1['val'], splits2['val'], "Val splits should be identical")
        self.assertEqual(splits1['test'], splits2['test'], "Test splits should be identical")

    def test_create_group_split_ratio(self):
        """Test that split ratios are approximately correct."""
        splits = create_group_split(self.data_dir, ratios=(0.8, 0.1, 0.1), seed=42)
        train = splits['train']
        val = splits['val']
        test = splits['test']
        
        self.assertAlmostEqual(len(train) / self.total_groups, 0.8, places=3, 
                               msg="Train ratio should be approximately 0.8")
        self.assertAlmostEqual(len(val) / self.total_groups, 0.1, places=3, 
                               msg="Val ratio should be approximately 0.1")
        self.assertAlmostEqual(len(test) / self.total_groups, 0.1, places=3, 
                               msg="Test ratio should be approximately 0.1")

    def test_sample_labeled_subset_size(self):
        """Test that labeled subset sampling returns correct size."""
        splits = create_group_split(self.data_dir, seed=42)
        train_groups = splits['train']
        fraction = 0.1
        sampled = sample_labeled_subset(train_groups, fraction, seed=42)
        
        expected_size = int(len(train_groups) * fraction)
        self.assertAlmostEqual(len(sampled), expected_size, delta=expected_size * 0.01,
                               msg="Sampled subset should be approximately 10% of train groups")

    def test_sample_labeled_subset_deterministic(self):
        """Test that sampling is deterministic."""
        splits = create_group_split(self.data_dir, seed=42)
        train_groups = splits['train']
        fraction = 0.1
        
        sampled1 = sample_labeled_subset(train_groups, fraction, seed=42)
        sampled2 = sample_labeled_subset(train_groups, fraction, seed=42)
        
        self.assertEqual(sampled1, sampled2, "Sampling should be deterministic")


if __name__ == '__main__':
    unittest.main()
