import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.downstream_pipeline import (
    DEFAULT_F1_THRESHOLD_CANDIDATES,
    DownstreamModel,
    LabeledSpectraDataset,
    collect_predictions,
    decode_label_row,
    evaluate_test_and_save_predictions,
    evaluate_predictions,
    find_eligible_labeled_groups,
    make_loader,
    multitask_loss,
    sample_labeled_groups,
    sample_validation_groups,
    save_json_once,
    select_f1_thresholds,
    select_f1_thresholds_streaming,
    summarize_training_support,
)
from scripts.pretrain_pipeline import ChannelStats


class TinyEncoder(nn.Module):
    output_dim = 4

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, self.output_dim)
        self.dropout = nn.Dropout(0.5)

    def forward(self, spectrum, valid_mask):
        encoded = self.dropout(self.projection(spectrum.unsqueeze(-1)))
        return encoded * valid_mask.unsqueeze(-1).to(encoded.dtype)

    def pool(self, encoded, valid_mask):
        weights = valid_mask.unsqueeze(-1).to(encoded.dtype)
        return (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class TestDownstreamPipeline(unittest.TestCase):
    def test_label_decoding_keeps_ods_out_of_ppm_targets(self):
        detection, log_ppm, regression_mask = decode_label_row(
            [4, 9],
            [250.0, np.nan],
            [np.nan, 0.4],
            detection_ids=[4, 9, 12],
            regression_ids=[4, 9, 12],
        )
        np.testing.assert_array_equal(detection, [1.0, 1.0, 0.0])
        np.testing.assert_array_equal(regression_mask, [True, False, False])
        self.assertAlmostEqual(float(log_ppm[0]), np.log10(250.0), places=6)
        np.testing.assert_array_equal(log_ppm[1:], [0.0, 0.0])

    def test_label_decoding_rejects_overlapping_ppm_and_ods(self):
        with self.assertRaisesRegex(ValueError, "both ppm and ODS"):
            decode_label_row([3], [10.0], [0.2], [3], [3])

    def test_labeled_group_selection_is_deterministic_and_requires_three_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "spectra_0000.h5"
            group_ids = np.repeat(np.arange(4, dtype=np.int64), 3)
            offsets = np.arange(13, dtype=np.int64)
            offsets[6] = 5
            offsets[7:] += -1
            with h5py.File(path, "w") as handle:
                handle.create_dataset("group_id", data=group_ids)
                handle.create_dataset("component_offsets", data=offsets)
            eligible = find_eligible_labeled_groups([path], {0, 1, 2, 3})
            np.testing.assert_array_equal(eligible, [0, 2, 3])
            first = sample_labeled_groups(eligible, fraction=0.67, seed=82)
            second = sample_labeled_groups(eligible, fraction=0.67, seed=82)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(len(first), 2)

    def test_validation_group_sampling_and_dataset_subset_keep_group_rows_together(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "spectra_0000.h5"
            group_ids = np.repeat(np.arange(20, dtype=np.int64), 3)
            offsets = np.arange(61, dtype=np.int64)
            labels = np.tile(np.array([2], dtype=np.int32), 60)
            with h5py.File(path, "w") as handle:
                handle.create_dataset("group_id", data=group_ids)
                handle.create_dataset("component_offsets", data=offsets)
                handle.create_dataset("component_ids", data=labels)
                handle.create_dataset("component_ppm", data=np.full(60, 25.0, dtype=np.float32))
                handle.create_dataset("optical_depth_scale", data=np.full(60, np.nan, dtype=np.float32))
                handle.create_dataset("spectra", data=np.ones((60, 257), dtype=np.float32))
                handle.create_dataset("valid_mask", data=np.ones((60, 257), dtype=np.uint8))

            first = sample_validation_groups(range(100), fraction=0.1, seed=2028)
            second = sample_validation_groups(range(100), fraction=0.1, seed=2028)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(len(first), 10)

            full = LabeledSpectraDataset([path], set(range(20)), [2], [2])
            monitor = full.subset_groups({3, 5})
            self.assertEqual(len(monitor), 6)
            self.assertEqual(monitor.selected_groups, {3, 5})
            self.assertTrue(set(monitor.group_ids.tolist()).issubset({3, 5}))
            monitor.close()
            full.close()

    def test_training_support_counts_distinct_groups_and_separates_ods_from_ppm(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "spectra_0000.h5"
            group_ids = np.repeat(np.array([10, 11], dtype=np.int64), 3)
            with h5py.File(path, "w") as handle:
                handle.create_dataset("group_id", data=group_ids)
                handle.create_dataset("component_offsets", data=np.arange(7, dtype=np.int64))
                handle.create_dataset("component_ids", data=np.full(6, 4, dtype=np.int32))
                handle.create_dataset(
                    "component_ppm",
                    data=np.array([np.nan] * 3 + [100.0] * 3, dtype=np.float32),
                )
                handle.create_dataset(
                    "optical_depth_scale",
                    data=np.array([0.3] * 3 + [np.nan] * 3, dtype=np.float32),
                )
            support = summarize_training_support([path], [10, 11], [4])
            self.assertEqual(support["detection_group_counts"][4], 2)
            self.assertEqual(support["ppm_group_counts"][4], 1)

    def test_save_json_once_allows_identical_reruns_but_preserves_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "result.json"
            save_json_once(path, {"seed": 2028, "groups": [1, 2]})
            save_json_once(path, {"seed": 2028, "groups": [1, 2]})
            with self.assertRaises(FileExistsError):
                save_json_once(path, {"seed": 7, "groups": [1, 2]})

    def test_multitask_loss_masks_ods_and_absent_gases(self):
        output = {
            "detection_logits": torch.zeros((1, 2), requires_grad=True),
            "concentration_log10_ppm": torch.tensor([[2.0, 100.0]], requires_grad=True),
        }
        targets = torch.tensor([[1.0, 1.0]])
        concentration = torch.tensor([[1.0, 999.0]])
        mask = torch.tensor([[True, False]])
        total, detection_loss, regression_loss = multitask_loss(
            output, targets, concentration, mask
        )
        self.assertAlmostEqual(float(detection_loss), float(np.log(2.0)), places=6)
        self.assertAlmostEqual(float(regression_loss), 1.0, places=6)
        self.assertAlmostEqual(float(total), float(np.log(2.0) + 1.0), places=6)

        no_ppm = torch.zeros_like(mask)
        _, _, empty_regression_loss = multitask_loss(
            output, targets, concentration, no_ppm
        )
        self.assertEqual(float(empty_regression_loss), 0.0)

    def test_frozen_encoder_weights_and_mode_are_preserved(self):
        model = DownstreamModel(TinyEncoder(), 3, 2, freeze_encoder=True)
        before = [parameter.detach().clone() for parameter in model.encoder.parameters()]
        model.train()
        self.assertFalse(model.encoder.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.encoder.parameters()))
        output = model(torch.randn(2, 5), torch.ones(2, 5, dtype=torch.bool))
        loss = output["detection_logits"].sum() + output["concentration_log10_ppm"].sum()
        loss.backward()
        for expected, actual in zip(before, model.encoder.parameters()):
            torch.testing.assert_close(actual, expected)
            self.assertIsNone(actual.grad)

    def test_default_threshold_search_reaches_below_previous_floor(self):
        self.assertEqual(len(DEFAULT_F1_THRESHOLD_CANDIDATES), 48)
        self.assertAlmostEqual(min(DEFAULT_F1_THRESHOLD_CANDIDATES), 1e-4)
        self.assertAlmostEqual(max(DEFAULT_F1_THRESHOLD_CANDIDATES), 0.9999)
        probabilities = np.array([[0.02], [0.0005], [0.0003], [0.0002]])
        targets = np.array([[1], [0], [1], [0]], dtype=np.uint8)
        thresholds, reports = select_f1_thresholds(probabilities, targets)
        self.assertLess(float(thresholds[0]), 0.05)
        self.assertEqual(reports[0]["validation_threshold_status"], "selected")
        boundary_thresholds, boundary_reports = select_f1_thresholds(
            np.array([[0.0002], [0.00005], [0.00015], [0.00002]]),
            targets,
        )
        self.assertAlmostEqual(float(boundary_thresholds[0]), 1e-4, places=9)
        self.assertEqual(
            boundary_reports[0]["validation_threshold_status"],
            "selected_at_lower_search_boundary",
        )
        upper_thresholds, upper_reports = select_f1_thresholds(
            np.array([[0.95], [0.85], [0.10], [0.05]], dtype=np.float32),
            np.array([[1], [0], [0], [0]], dtype=np.uint8),
            candidates=(0.2, 0.9),
        )
        self.assertAlmostEqual(float(upper_thresholds[0]), 0.9)
        self.assertEqual(
            upper_reports[0]["validation_threshold_status"],
            "selected_at_upper_search_boundary",
        )
        self.assertEqual(upper_reports[0]["threshold"], float(upper_thresholds[0]))

    def test_inference_outputs_thresholds_and_metrics(self):
        model = DownstreamModel(TinyEncoder(), 2, 1, freeze_encoder=True)
        samples = []
        for group_id, present in [(10, 1.0), (11, 0.0)]:
            samples.append(
                {
                    "spectrum": torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
                    "valid_mask": torch.ones(5, dtype=torch.bool),
                    "group_id": torch.tensor(group_id),
                    "detection_target": torch.tensor([present, 0.0]),
                    "concentration_log10": torch.tensor([2.0]),
                    "regression_mask": torch.tensor([present > 0]),
                    "ppm_label_count": torch.tensor(int(present > 0)),
                    "ods_label_count": torch.tensor(0),
                }
            )
        loader = DataLoader(samples, batch_size=2)
        predictions = collect_predictions(
            model,
            loader,
            ChannelStats(np.zeros(5, dtype=np.float32), np.ones(5, dtype=np.float32)),
            thresholds=np.array([0.5, 0.5]),
            device=torch.device("cpu"),
        )
        self.assertEqual(predictions["detection_probability"].shape, (2, 2))
        self.assertEqual(predictions["concentration_log10_prediction"].shape, (2, 1))
        self.assertEqual(predictions["group_id"].tolist(), [10, 11])

        thresholds, reports = select_f1_thresholds(
            np.array([[0.9], [0.2], [0.7], [0.1]]),
            np.array([[1], [0], [1], [0]]),
            candidates=[0.25, 0.5, 0.75],
        )
        self.assertEqual(thresholds.shape, (1,))
        self.assertEqual(reports[0]["validation_threshold_status"], "selected")
        metrics = evaluate_predictions(
            predictions,
            detection_ids=[4, 9],
            regression_ids=[4],
            component_names={4: "Gas A", 9: "Gas B"},
            minimum_training_groups=20,
        )
        self.assertEqual(metrics["sample_count"], 2)
        self.assertEqual(metrics["detection"]["evaluated_class_count"], 2)
        self.assertEqual(len(metrics["detection"]["per_gas"]), 2)
        self.assertEqual(metrics["concentration"]["evaluated_class_count"], 1)

    def test_streaming_validation_and_prediction_shards(self):
        model = DownstreamModel(TinyEncoder(), 2, 1, freeze_encoder=True)
        samples = [
            {
                "spectrum": torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
                "valid_mask": torch.ones(5, dtype=torch.bool),
                "group_id": torch.tensor(group_id),
                "detection_target": torch.tensor(target, dtype=torch.float32),
                "concentration_log10": torch.tensor([2.0]),
                "regression_mask": torch.tensor([True]),
                "ppm_label_count": torch.tensor(1),
                "ods_label_count": torch.tensor(0),
            }
            for group_id, target in [(20, [1.0, 0.0]), (21, [0.0, 1.0])]
        ]
        loader = DataLoader(samples, batch_size=1)
        stats = ChannelStats(np.zeros(5, dtype=np.float32), np.ones(5, dtype=np.float32))
        thresholds, report = select_f1_thresholds_streaming(
            model, loader, stats, torch.device("cpu"), candidates=[0.25, 0.5, 0.75]
        )
        self.assertEqual(thresholds.shape, (2,))
        self.assertEqual(len(report), 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics, manifest = evaluate_test_and_save_predictions(
                model,
                loader,
                stats,
                thresholds,
                detection_ids=[4, 9],
                regression_ids=[4],
                component_names={4: "Gas A", 9: "Gas B"},
                minimum_training_groups=20,
                output_dir=Path(temp_dir),
                device=torch.device("cpu"),
                shard_size=1,
            )
            self.assertEqual(metrics["sample_count"], 2)
            self.assertEqual(manifest["shard_count"], 2)
            self.assertEqual(metrics["concentration"]["ppm_target_count"], 2)
            self.assertTrue(
                (Path(temp_dir) / "test_predictions" / "part_00000.npz").is_file()
            )

    def test_dataloader_helper_rejects_invalid_batch_size(self):
        with self.assertRaisesRegex(ValueError, "batch_size"):
            make_loader([], batch_size=0, shuffle=False, seed=1)


if __name__ == "__main__":
    unittest.main()
