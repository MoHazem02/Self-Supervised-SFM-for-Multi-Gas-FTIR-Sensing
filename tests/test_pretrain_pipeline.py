import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from scripts.pretrain_pipeline import (
    H5SplitDataset,
    build_split_datasets,
    fit_dataset_stats,
    fit_training_stats,
)


class TestPretrainPipeline(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.file_path = self.data_dir / "spectra_0000.h5"

        group_ids = np.repeat(np.arange(30, dtype=np.int64), 3)
        spectra = np.repeat(group_ids[:, None], 257, axis=1).astype(np.float32)
        spectra += np.tile(np.arange(3, dtype=np.float32), 30)[:, None] * 0.1
        valid_mask = np.ones_like(spectra, dtype=np.uint8)
        valid_mask[:, 0] = 0
        spectra[:, 0] = 999.0
        with h5py.File(self.file_path, "w") as handle:
            handle.create_dataset("group_id", data=group_ids)
            handle.create_dataset("spectra", data=spectra)
            handle.create_dataset("valid_mask", data=valid_mask)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_group_sampling_is_deterministic_disjoint_and_keeps_all_rows(self):
        train_groups = set(range(20))
        val_groups = set(range(20, 30))
        train_a, val_a = build_split_datasets(
            self.data_dir,
            train_groups,
            val_groups,
            max_train_groups=7,
            max_val_groups=4,
            seed=81,
            val_seed=91,
        )
        train_b, val_b = build_split_datasets(
            self.data_dir,
            train_groups,
            val_groups,
            max_train_groups=7,
            max_val_groups=4,
            seed=81,
            val_seed=91,
        )

        self.assertEqual(train_a.selected_groups, train_b.selected_groups)
        self.assertEqual(val_a.selected_groups, val_b.selected_groups)
        self.assertTrue(train_a.selected_groups.isdisjoint(val_a.selected_groups))
        self.assertEqual(len(train_a), 3 * len(train_a.selected_groups))
        self.assertEqual(len(val_a), 3 * len(val_a.selected_groups))
        train_a.close()
        train_b.close()
        val_a.close()
        val_b.close()

    def test_normalization_uses_only_selected_valid_training_groups(self):
        selected_train_groups = {1, 4}
        stats = fit_training_stats(
            [self.file_path],
            selected_train_groups,
            chunk_rows=7,
        )

        selected_values = np.concatenate(
            [
                np.full(3, group_id, dtype=np.float32)
                + np.arange(3, dtype=np.float32) * 0.1
                for group_id in sorted(selected_train_groups)
            ]
        )
        self.assertAlmostEqual(stats.mean[1], selected_values.mean(), places=6)
        self.assertAlmostEqual(stats.std[1], selected_values.std(), places=6)
        self.assertAlmostEqual(stats.mean[0], stats.mean[1], places=6)

    def test_selected_dataset_stats_read_only_selected_group_rows(self):
        selected_train_groups = {1, 4}
        dataset = H5SplitDataset([self.file_path], selected_train_groups)
        try:
            stats = fit_dataset_stats(dataset, chunk_rows=2)
        finally:
            dataset.close()

        selected_values = np.concatenate(
            [
                np.full(3, group_id, dtype=np.float32)
                + np.arange(3, dtype=np.float32) * 0.1
                for group_id in sorted(selected_train_groups)
            ]
        )
        self.assertAlmostEqual(stats.mean[1], selected_values.mean(), places=6)
        self.assertAlmostEqual(stats.std[1], selected_values.std(), places=6)

    def test_overlapping_input_splits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            build_split_datasets(
                self.data_dir,
                {1, 2},
                {2, 3},
                max_train_groups=1,
                max_val_groups=1,
            )


if __name__ == "__main__":
    unittest.main()
