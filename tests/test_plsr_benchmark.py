import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.plsr_benchmark import (
    RepresentationPreprocessor,
    SpectraArrays,
    distort_batch,
    fit_plsr_variants,
    select_score_thresholds,
    write_csv,
)


class TestPLSRBenchmark(unittest.TestCase):
    def test_representation_preprocessor_fits_valid_training_channels_only(self):
        spectra = np.array([[0.2, 1.0], [0.8, 1.0]], dtype=np.float32)
        mask = np.array([[True, False], [True, True]])
        preprocessor = RepresentationPreprocessor("transmittance").fit(spectra, mask)
        transformed = preprocessor.transform(spectra, mask)
        self.assertAlmostEqual(float(preprocessor.mean[0]), 0.5)
        self.assertAlmostEqual(float(preprocessor.mean[1]), 1.0)
        self.assertTrue(np.all(np.isfinite(transformed)))
        self.assertAlmostEqual(float(transformed[0, 0]), float(spectra[0, 0]))
        self.assertAlmostEqual(float(transformed[0, 1]), float(preprocessor.mean[1]))

    def test_absorbance_conversion_and_invalid_channel_imputation(self):
        spectra = np.array([[0.1, 0.5], [0.2, 0.8]], dtype=np.float32)
        mask = np.array([[True, False], [True, True]])
        preprocessor = RepresentationPreprocessor("absorbance").fit(spectra, mask)
        transformed = preprocessor.transform(spectra[:1], mask[:1])
        self.assertAlmostEqual(float(transformed[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(transformed[0, 1]), float(preprocessor.mean[1]), places=6)

    def test_score_thresholds_are_selected_from_validation_scores(self):
        scores = np.array([[0.9], [0.2], [0.1], [0.05]], dtype=np.float32)
        targets = np.array([[1], [0], [1], [0]], dtype=np.uint8)
        thresholds, reports = select_score_thresholds(scores, targets, quantile_count=9)
        self.assertEqual(thresholds.shape, (1,))
        self.assertLessEqual(float(thresholds[0]), 0.2)
        self.assertEqual(reports[0]["validation_threshold_status"], "selected")
        used_prediction = scores[:, 0] >= thresholds[0]
        tp = np.logical_and(targets[:, 0].astype(bool), used_prediction).sum()
        fp = np.logical_and(~targets[:, 0].astype(bool), used_prediction).sum()
        fn = np.logical_and(targets[:, 0].astype(bool), ~used_prediction).sum()
        expected_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        self.assertAlmostEqual(reports[0]["validation_f1"], expected_f1)

    def test_distortions_are_deterministic_and_shift_updates_valid_mask(self):
        spectra = np.full((2, 5), 0.9, dtype=np.float32)
        valid = np.ones((2, 5), dtype=bool)
        first, first_mask = distort_batch(
            spectra, valid, "baseline_drift", 0.03, np.random.default_rng(42)
        )
        second, second_mask = distort_batch(
            spectra, valid, "baseline_drift", 0.03, np.random.default_rng(42)
        )
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_mask, second_mask)
        shifted, shifted_mask = distort_batch(
            spectra, valid, "wavenumber_shift", 2, np.random.default_rng(42)
        )
        self.assertFalse(shifted_mask[0, :2].any())
        self.assertTrue(shifted_mask[0, 2:].all())
        np.testing.assert_array_equal(shifted[~shifted_mask], 0.0)
        shifted_left, shifted_left_mask = distort_batch(
            spectra, valid, "wavenumber_shift", -2, np.random.default_rng(42)
        )
        self.assertTrue(shifted_left_mask[0, :3].all())
        self.assertFalse(shifted_left_mask[0, 3:].any())
        np.testing.assert_array_equal(shifted_left[~shifted_left_mask], 0.0)
        dropped, dropped_mask = distort_batch(
            spectra, valid, "channel_dropout", 0.4, np.random.default_rng(42)
        )
        self.assertEqual(int((~dropped_mask[0]).sum()), 2)
        self.assertTrue(np.all(dropped[~dropped_mask] == 0.0))

    def test_multioutput_plsr_fits_detection_and_ppm_only_concentration(self):
        rng = np.random.default_rng(8)
        row_count = 48
        spectra = rng.uniform(0.2, 1.0, size=(row_count, 6)).astype(np.float32)
        valid_mask = np.ones_like(spectra, dtype=bool)
        detection = (spectra[:, :2] > 0.6).astype(np.uint8)
        log_ppm = np.zeros((row_count, 2), dtype=np.float32)
        regression_mask = detection.astype(bool)
        log_ppm[regression_mask] = 1.0 + spectra[:, :2][regression_mask]
        ods_count = np.zeros(row_count, dtype=np.int16)
        ods_count[::5] = 1

        def arrays(start, stop):
            return SpectraArrays(
                spectra=spectra[start:stop],
                valid_mask=valid_mask[start:stop],
                group_id=np.arange(start, stop, dtype=np.int64),
                detection_target=detection[start:stop],
                concentration_log10_target=log_ppm[start:stop],
                regression_mask=regression_mask[start:stop],
                ppm_label_count=regression_mask[start:stop].sum(axis=1).astype(np.int16),
                ods_label_count=ods_count[start:stop],
            )

        train = arrays(0, 36)
        validation = arrays(36, 48)
        variants = fit_plsr_variants(
            train,
            validation,
            detection_component_ids=[4, 9],
            regression_component_ids=[4, 9],
            component_candidates=[1, 2],
            minimum_training_groups=1,
        )
        self.assertEqual({variant.representation for variant in variants}, {"transmittance", "absorbance"})
        for variant in variants:
            self.assertEqual(variant.detection_model.n_components, variant.detection_components)
            self.assertEqual(variant.concentration_model.n_components, variant.concentration_components)
            self.assertEqual(variant.detection_thresholds.shape, (2,))
            for gas_index, gas_id in enumerate((4, 9)):
                expected_support = np.unique(
                    train.group_id[
                        (train.ods_label_count == 0)
                        & train.regression_mask[:, gas_index]
                    ]
                ).size
                self.assertEqual(
                    variant.effective_ppm_training_support[gas_id],
                    expected_support,
                )

    def test_write_csv_accepts_detection_and_regression_metric_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "metrics.csv"
            write_csv(path, [{"task": "detection", "F1": 0.5}, {"task": "regression", "MAE_ppm": 4.0}])
            contents = path.read_text(encoding="utf-8-sig")
            self.assertIn("task,F1,MAE_ppm", contents)
            self.assertIn("detection,0.5,", contents)
            self.assertIn("regression,,4.0", contents)


if __name__ == "__main__":
    unittest.main()
