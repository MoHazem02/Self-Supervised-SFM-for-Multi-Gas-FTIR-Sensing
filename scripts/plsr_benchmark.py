"""PLSR baseline and shared-input robustness evaluation for M5."""
from __future__ import annotations

import csv
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.cross_decomposition import PLSRegression
from scipy.ndimage import shift as cubic_shift
from torch.utils.data import DataLoader, Dataset

from scripts.downstream_pipeline import select_f1_thresholds
from scripts.pretrain_pipeline import ChannelStats, normalize_batch


@dataclass
class SpectraArrays:
    spectra: np.ndarray
    valid_mask: np.ndarray
    group_id: np.ndarray
    detection_target: np.ndarray
    concentration_log10_target: np.ndarray
    regression_mask: np.ndarray
    ppm_label_count: np.ndarray
    ods_label_count: np.ndarray


@dataclass
class PLSVariant:
    representation: str
    preprocessor: "RepresentationPreprocessor"
    detection_model: PLSRegression
    concentration_model: PLSRegression
    detection_thresholds: np.ndarray
    detection_threshold_report: list[dict[str, Any]]
    detection_components: int
    concentration_components: int
    validation_detection_macro_f1: float
    validation_concentration_macro_log_rmse: float
    effective_ppm_training_support: dict[int, int]


class RepresentationPreprocessor:
    """Impute invalid channels with training-only per-channel means."""

    def __init__(self, representation: str) -> None:
        if representation not in {"transmittance", "absorbance"}:
            raise ValueError(f"Unknown spectral representation: {representation}")
        self.representation = representation
        self.mean: np.ndarray | None = None

    def _convert(self, spectra: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        values = np.asarray(spectra, dtype=np.float32)
        mask = np.asarray(valid_mask, dtype=bool)
        if values.shape != mask.shape or values.ndim != 2:
            raise ValueError("Spectra and validity masks must be matching 2D arrays.")
        if not np.isfinite(values[mask]).all():
            raise ValueError("Valid spectral channels must be finite.")
        converted = values.copy()
        if self.representation == "absorbance":
            converted[mask] = -np.log10(np.clip(converted[mask], 1e-6, None))
        converted[~mask] = 0.0
        return converted

    def fit(self, spectra: np.ndarray, valid_mask: np.ndarray) -> "RepresentationPreprocessor":
        converted = self._convert(spectra, valid_mask)
        mask = np.asarray(valid_mask, dtype=bool)
        counts = mask.sum(axis=0)
        if np.any(counts == 0):
            raise ValueError("Every channel needs at least one valid training observation.")
        self.mean = (converted.sum(axis=0, dtype=np.float64) / counts).astype(np.float32)
        return self

    def transform(self, spectra: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("RepresentationPreprocessor must be fitted on training data.")
        converted = self._convert(spectra, valid_mask)
        mask = np.asarray(valid_mask, dtype=bool)
        converted[~mask] = np.broadcast_to(self.mean, converted.shape)[~mask]
        return converted


def collect_dataset_arrays(dataset: Dataset, batch_size: int = 1024) -> SpectraArrays:
    """Materialize one labeled split in bounded batches for CPU PLS fitting."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    fields: dict[str, list[np.ndarray]] = {
        "spectra": [],
        "valid_mask": [],
        "group_id": [],
        "detection_target": [],
        "concentration_log10_target": [],
        "regression_mask": [],
        "ppm_label_count": [],
        "ods_label_count": [],
    }
    for batch in loader:
        fields["spectra"].append(batch["spectrum"].numpy().astype(np.float32, copy=False))
        fields["valid_mask"].append(batch["valid_mask"].numpy().astype(bool, copy=False))
        fields["group_id"].append(batch["group_id"].numpy().astype(np.int64, copy=False))
        fields["detection_target"].append(
            batch["detection_target"].numpy().astype(np.uint8, copy=False)
        )
        fields["concentration_log10_target"].append(
            batch["concentration_log10"].numpy().astype(np.float32, copy=False)
        )
        fields["regression_mask"].append(
            batch["regression_mask"].numpy().astype(bool, copy=False)
        )
        fields["ppm_label_count"].append(
            batch["ppm_label_count"].numpy().astype(np.int16, copy=False)
        )
        fields["ods_label_count"].append(
            batch["ods_label_count"].numpy().astype(np.int16, copy=False)
        )
    if not fields["group_id"]:
        raise ValueError("Cannot materialize an empty labeled dataset.")
    return SpectraArrays(**{key: np.concatenate(value, axis=0) for key, value in fields.items()})


def select_score_thresholds(
    scores: np.ndarray,
    targets: np.ndarray,
    quantile_count: int = 101,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Select score cutoffs from validation-score quantiles for uncalibrated PLS outputs."""
    scores = np.asarray(scores, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.uint8)
    if scores.shape != targets.shape or scores.ndim != 2:
        raise ValueError("Validation scores and targets must have matching 2D shapes.")
    if quantile_count < 3 or not np.isfinite(scores).all():
        raise ValueError("Need finite validation scores and at least three quantiles.")
    quantiles = np.linspace(0.0, 1.0, quantile_count)
    thresholds = np.empty(scores.shape[1], dtype=np.float32)
    reports: list[dict[str, Any]] = []
    for column in range(scores.shape[1]):
        truth = targets[:, column].astype(bool)
        if not truth.any() or truth.all():
            thresholds[column] = 0.5
            reports.append(
                {"threshold": 0.5, "validation_threshold_status": "fallback_single_class"}
            )
            continue
        candidates = np.unique(
            np.quantile(scores[:, column], quantiles).astype(np.float32)
        )
        candidates = np.unique(
            np.concatenate(
                (
                    np.nextafter(candidates[0], np.float32(-np.inf))[None],
                    candidates,
                    np.nextafter(candidates[-1], np.float32(np.inf))[None],
                )
            )
        )
        best_f1 = -1.0
        best_threshold = float(candidates[0])
        for threshold in candidates:
            predicted = scores[:, column] >= threshold
            tp = int(np.logical_and(truth, predicted).sum())
            fp = int(np.logical_and(~truth, predicted).sum())
            fn = int(np.logical_and(truth, ~predicted).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best_f1 or (f1 == best_f1 and threshold > best_threshold):
                best_f1 = float(f1)
                best_threshold = float(threshold)
        thresholds[column] = np.float32(best_threshold)
        reports.append(
            {
                "threshold": float(thresholds[column]),
                "validation_f1": best_f1,
                "validation_threshold_status": "selected",
            }
        )
    return thresholds, reports


def _macro_f1(target: np.ndarray, prediction: np.ndarray) -> float:
    truth = np.asarray(target, dtype=bool)
    predicted = np.asarray(prediction, dtype=bool)
    tp = np.logical_and(truth, predicted).sum(axis=0)
    fp = np.logical_and(~truth, predicted).sum(axis=0)
    fn = np.logical_and(truth, ~predicted).sum(axis=0)
    return float(np.mean(2 * tp / np.maximum(2 * tp + fp + fn, 1)))


def _regression_target(arrays: SpectraArrays) -> np.ndarray:
    """Build log10(ppm+1) outputs, with zero for absent gases, for ppm-only rows."""
    target = np.zeros_like(arrays.concentration_log10_target, dtype=np.float32)
    valid = arrays.regression_mask
    target[valid] = np.log10(np.power(10.0, arrays.concentration_log10_target[valid]) + 1.0)
    return target


def _candidate_components(requested: Sequence[int], rows: int, columns: int) -> list[int]:
    valid = sorted({int(value) for value in requested if 0 < int(value) < min(rows, columns)})
    if not valid:
        raise ValueError("No valid PLS component candidates for the selected training rows.")
    return valid


def fit_plsr_variants(
    train: SpectraArrays,
    validation: SpectraArrays,
    detection_component_ids: Sequence[int],
    regression_component_ids: Sequence[int],
    component_candidates: Sequence[int] = (2, 4, 8, 12, 16),
    minimum_training_groups: int = 20,
) -> list[PLSVariant]:
    """Tune PLS component counts on validation and fit final T/absorbance estimators."""
    if minimum_training_groups < 1:
        raise ValueError("minimum_training_groups must be positive.")
    if train.detection_target.shape[1] != len(detection_component_ids):
        raise ValueError("Training detection columns do not match detection component IDs.")
    if train.concentration_log10_target.shape[1] != len(regression_component_ids):
        raise ValueError("Training regression columns do not match regression component IDs.")
    variants: list[PLSVariant] = []
    for representation in ("transmittance", "absorbance"):
        preprocessor = RepresentationPreprocessor(representation).fit(
            train.spectra, train.valid_mask
        )
        x_train = preprocessor.transform(train.spectra, train.valid_mask)
        x_validation = preprocessor.transform(validation.spectra, validation.valid_mask)
        det_candidates = _candidate_components(
            component_candidates, x_train.shape[0], x_train.shape[1]
        )
        det_best: tuple[float, int, PLSRegression, np.ndarray, list[dict[str, Any]]] | None = None
        y_detection = train.detection_target.astype(np.float32)
        y_validation = validation.detection_target
        for components in det_candidates:
            model = PLSRegression(n_components=components, scale=True, max_iter=500, tol=1e-6)
            model.fit(x_train, y_detection)
            validation_scores = model.predict(x_validation).astype(np.float32)
            thresholds, threshold_report = select_score_thresholds(
                validation_scores, y_validation
            )
            score = _macro_f1(y_validation, validation_scores >= thresholds[None, :])
            if det_best is None or score > det_best[0]:
                det_best = (score, components, model, thresholds, threshold_report)
        if det_best is None:
            raise RuntimeError("No PLS detection model was fitted.")

        ppm_rows = train.ods_label_count == 0
        if not ppm_rows.any():
            raise ValueError("No ODS-free training rows available for PLS concentration regression.")
        effective_ppm_support = {
            int(gas_id): int(
                np.unique(
                    train.group_id[ppm_rows & train.regression_mask[:, gas_index]]
                ).size
            )
            for gas_index, gas_id in enumerate(regression_component_ids)
        }
        x_regression = x_train[ppm_rows]
        y_regression = _regression_target(train)[ppm_rows]
        reg_candidates = _candidate_components(
            component_candidates, x_regression.shape[0], x_regression.shape[1]
        )
        validation_ppm_rows = validation.ods_label_count == 0
        if not validation_ppm_rows.any():
            raise ValueError("No ODS-free validation rows available for PLS component selection.")
        reg_best: tuple[float, int, PLSRegression] | None = None
        validation_target = _regression_target(validation)
        for components in reg_candidates:
            model = PLSRegression(n_components=components, scale=True, max_iter=500, tol=1e-6)
            model.fit(x_regression, y_regression)
            predicted = model.predict(x_validation[validation_ppm_rows]).astype(np.float32)
            observed = validation_target[validation_ppm_rows]
            mask = validation.regression_mask[validation_ppm_rows]
            per_gas_rmse = []
            for gas_index in range(mask.shape[1]):
                gas_id = int(regression_component_ids[gas_index])
                if effective_ppm_support[gas_id] < minimum_training_groups:
                    continue
                gas_mask = mask[:, gas_index]
                if gas_mask.any():
                    per_gas_rmse.append(
                        float(np.sqrt(np.mean(np.square(predicted[gas_mask, gas_index] - observed[gas_mask, gas_index]))))
                    )
            if not per_gas_rmse:
                raise ValueError(
                    "No PLS concentration class meets the training-only support floor "
                    "after excluding ODS-contaminated training rows."
                )
            score = float(np.mean(per_gas_rmse))
            if reg_best is None or score < reg_best[0]:
                reg_best = (score, components, model)
        if reg_best is None:
            raise RuntimeError("No PLS concentration model was fitted.")
        variants.append(
            PLSVariant(
                representation=representation,
                preprocessor=preprocessor,
                detection_model=det_best[2],
                concentration_model=reg_best[2],
                detection_thresholds=det_best[3],
                detection_threshold_report=det_best[4],
                detection_components=det_best[1],
                concentration_components=reg_best[1],
                validation_detection_macro_f1=det_best[0],
                validation_concentration_macro_log_rmse=reg_best[0],
                effective_ppm_training_support=effective_ppm_support,
            )
        )
    return variants


def load_neural_checkpoint(
    model: torch.nn.Module, checkpoint_path: Path, device: torch.device
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint has no model state dict: {checkpoint_path}")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()


def select_neural_validation_thresholds(
    model: torch.nn.Module,
    validation: SpectraArrays,
    stats: ChannelStats,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(validation.group_id), batch_size):
            stop = min(start + batch_size, len(validation.group_id))
            spectrum = torch.from_numpy(validation.spectra[start:stop]).to(device)
            valid = torch.from_numpy(validation.valid_mask[start:stop]).to(device)
            normalized = normalize_batch(spectrum, valid, stats, device)
            output = model(normalized, valid)
            probabilities.append(torch.sigmoid(output["detection_logits"]).cpu().numpy())
    return select_f1_thresholds(
        np.concatenate(probabilities, axis=0), validation.detection_target
    )


def distort_batch(
    spectra: np.ndarray,
    valid_mask: np.ndarray,
    distortion: str,
    severity: float,
    rng: np.random.Generator,
    drift_degree: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one deterministic scenario to raw transmittance for all model families."""
    values = np.asarray(spectra, dtype=np.float32).copy()
    mask = np.asarray(valid_mask, dtype=bool).copy()
    if values.shape != mask.shape or values.ndim != 2:
        raise ValueError("Distortion input spectra and masks must have matching 2D shapes.")
    if distortion == "clean":
        return values, mask
    if distortion == "noise":
        if severity <= 0:
            raise ValueError("Noise SNR must be positive.")
        sigma = np.where(
            mask.any(axis=1),
            (np.abs(values) * mask).sum(axis=1) / mask.sum(axis=1),
            0.0,
        )
        noise = rng.normal(size=values.shape).astype(np.float32)
        values[mask] += (noise * (sigma[:, None] / severity))[mask]
    elif distortion == "baseline_drift":
        if severity < 0 or drift_degree < 0:
            raise ValueError("Drift amplitude and degree must be non-negative.")
        x = np.linspace(-1.0, 1.0, values.shape[1], dtype=np.float32)
        coefficients = rng.uniform(
            -severity, severity, size=(values.shape[0], drift_degree + 1)
        ).astype(np.float32)
        powers = np.power(x[None, :, None], np.arange(drift_degree + 1)[None, None, :])
        drift = np.sum(coefficients[:, None, :] * powers, axis=2)
        values[mask] += drift[mask]
    elif distortion == "wavenumber_shift":
        shift = int(severity)
        if shift == 0:
            raise ValueError("Wavenumber shift must be a non-zero channel count.")
        values = cubic_shift(
            values,
            shift=(0.0, float(shift)),
            order=3,
            mode="constant",
            cval=0.0,
            prefilter=True,
        )
        mask = cubic_shift(
            mask.astype(np.float32),
            shift=(0.0, float(shift)),
            order=0,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ) > 0.5
        values[~mask] = 0.0
    elif distortion == "channel_dropout":
        if not 0.0 < severity < 1.0:
            raise ValueError("Channel-dropout fraction must be in (0, 1).")
        for row in range(values.shape[0]):
            valid_indices = np.flatnonzero(mask[row])
            drop_count = int(np.floor(severity * valid_indices.size))
            if drop_count:
                dropped = rng.choice(valid_indices, size=drop_count, replace=False)
                mask[row, dropped] = False
                values[row, dropped] = 0.0
    else:
        raise ValueError(f"Unsupported distortion: {distortion}")
    values[~mask] = 0.0
    return values, mask


def _new_metrics_accumulator(
    detection_classes: int, regression_classes: int, thresholds: np.ndarray
) -> dict[str, Any]:
    return {
        "thresholds": thresholds,
        "tp": np.zeros(detection_classes, dtype=np.int64),
        "fp": np.zeros(detection_classes, dtype=np.int64),
        "fn": np.zeros(detection_classes, dtype=np.int64),
        "positive": np.zeros(detection_classes, dtype=np.int64),
        "predicted_positive": np.zeros(detection_classes, dtype=np.int64),
        "reg_count": np.zeros(regression_classes, dtype=np.int64),
        "reg_abs": np.zeros(regression_classes, dtype=np.float64),
        "reg_sq": np.zeros(regression_classes, dtype=np.float64),
        "reg_target_mean": np.zeros(regression_classes, dtype=np.float64),
        "reg_target_m2": np.zeros(regression_classes, dtype=np.float64),
        "sample_count": 0,
    }


def _update_metrics(
    accumulator: dict[str, Any],
    detection_target: np.ndarray,
    detection_scores: np.ndarray,
    concentration_prediction_ppm: np.ndarray,
    concentration_target_log10: np.ndarray,
    regression_mask: np.ndarray,
) -> None:
    target = detection_target.astype(bool)
    predicted = detection_scores >= accumulator["thresholds"][None, :]
    accumulator["tp"] += np.logical_and(target, predicted).sum(axis=0)
    accumulator["fp"] += np.logical_and(~target, predicted).sum(axis=0)
    accumulator["fn"] += np.logical_and(target, ~predicted).sum(axis=0)
    accumulator["positive"] += target.sum(axis=0)
    accumulator["predicted_positive"] += predicted.sum(axis=0)
    mask = regression_mask.astype(bool)
    target_ppm = np.power(10.0, concentration_target_log10.astype(np.float64))
    for gas_index in range(mask.shape[1]):
        selected = mask[:, gas_index]
        if not selected.any():
            continue
        errors = concentration_prediction_ppm[selected, gas_index] - target_ppm[selected, gas_index]
        batch_count = int(selected.sum())
        batch_targets = target_ppm[selected, gas_index]
        batch_mean = float(batch_targets.mean())
        batch_m2 = float(np.square(batch_targets - batch_mean).sum())
        previous_count = int(accumulator["reg_count"][gas_index])
        total_count = previous_count + batch_count
        delta = batch_mean - accumulator["reg_target_mean"][gas_index]
        accumulator["reg_target_mean"][gas_index] += delta * batch_count / total_count
        accumulator["reg_target_m2"][gas_index] += (
            batch_m2 + delta * delta * previous_count * batch_count / total_count
        )
        accumulator["reg_count"][gas_index] = total_count
        accumulator["reg_abs"][gas_index] += np.abs(errors).sum()
        accumulator["reg_sq"][gas_index] += np.square(errors).sum()
    accumulator["sample_count"] += target.shape[0]


def _finalize_metrics(
    accumulator: dict[str, Any],
    detection_ids: Sequence[int],
    regression_ids: Sequence[int],
    component_names: dict[int, str],
    training_detection_support: dict[int, int],
    training_ppm_support: dict[int, int],
    effective_plsr_ppm_support: dict[int, int],
    aggregate_regression_ids: set[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    detection_rows = []
    det_totals = np.zeros(3, dtype=np.int64)
    for i, gas_id_value in enumerate(detection_ids):
        gas_id = int(gas_id_value)
        tp, fp, fn = (int(accumulator[key][i]) for key in ("tp", "fp", "fn"))
        det_totals += (tp, fp, fn)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        detection_rows.append(
            {
                "component_id": gas_id,
                "gas": component_names[gas_id],
                "training_detection_group_support": training_detection_support[gas_id],
                "test_positive_rows": int(accumulator["positive"][i]),
                "validation_selected_threshold": float(accumulator["thresholds"][i]),
                "predicted_positive_rows": int(accumulator["predicted_positive"][i]),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": precision,
                "recall": recall,
                "F1": 2 * tp / max(2 * tp + fp + fn, 1),
            }
        )
    det_tp, det_fp, det_fn = (int(x) for x in det_totals)
    per_gas_f1 = [row["F1"] for row in detection_rows]
    regression_rows = []
    for i, gas_id_value in enumerate(regression_ids):
        gas_id = int(gas_id_value)
        count = int(accumulator["reg_count"][i])
        mae = float(accumulator["reg_abs"][i] / count) if count else None
        rmse = float(np.sqrt(accumulator["reg_sq"][i] / count)) if count else None
        sst = float(accumulator["reg_target_m2"][i])
        variance_floor = (
            np.finfo(np.float64).eps
            * max(count * accumulator["reg_target_mean"][i] ** 2, 1.0)
        )
        r2 = (
            float(1.0 - accumulator["reg_sq"][i] / sst)
            if count >= 2 and sst > variance_floor
            else None
        )
        regression_rows.append(
            {
                "component_id": gas_id,
                "gas": component_names[gas_id],
                "training_ppm_group_support": training_ppm_support[gas_id],
                "effective_plsr_training_ppm_group_support": effective_plsr_ppm_support[gas_id],
                "included_in_common_regression_aggregate": gas_id in aggregate_regression_ids,
                "ppm_labeled_test_rows": count,
                "MAE_ppm": mae,
                "RMSE_ppm": rmse,
                "R2_ppm": r2,
                "R2_status": (
                    "computed" if r2 is not None else "constant_or_insufficient_targets"
                ),
            }
        )
    aggregate_regression_rows = [
        row for row in regression_rows
        if row["component_id"] in aggregate_regression_ids
    ]
    evaluable_aggregate_rows = [
        row for row in aggregate_regression_rows if row["MAE_ppm"] is not None
    ]
    aggregate_mae = [row["MAE_ppm"] for row in evaluable_aggregate_rows]
    aggregate_rmse = [row["RMSE_ppm"] for row in evaluable_aggregate_rows]
    aggregate_r2 = [
        row["R2_ppm"] for row in evaluable_aggregate_rows if row["R2_ppm"] is not None
    ]
    metrics = {
        "sample_count": int(accumulator["sample_count"]),
        "detection_macro_f1": float(np.mean(per_gas_f1)),
        "detection_micro_f1": float(2 * det_tp / max(2 * det_tp + det_fp + det_fn, 1)),
        "concentration_macro_mae_ppm": float(np.mean(aggregate_mae)) if aggregate_mae else None,
        "concentration_macro_rmse_ppm": float(np.mean(aggregate_rmse)) if aggregate_rmse else None,
        "concentration_mean_per_gas_r2_ppm": float(np.mean(aggregate_r2)) if aggregate_r2 else None,
        "concentration_common_training_supported_class_count": len(aggregate_regression_ids),
        "concentration_aggregate_evaluated_class_count": len(evaluable_aggregate_rows),
    }
    return metrics, detection_rows + regression_rows


def evaluate_scenarios(
    test_dataset: Dataset,
    pls_variants: Sequence[PLSVariant],
    neural_models: dict[str, torch.nn.Module],
    neural_thresholds: dict[str, np.ndarray],
    stats: ChannelStats,
    device: torch.device,
    detection_ids: Sequence[int],
    regression_ids: Sequence[int],
    component_names: dict[int, str],
    detection_training_support: dict[int, int],
    ppm_training_support: dict[int, int],
    batch_size: int = 1024,
    seed: int = 2027,
    minimum_training_groups: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate every method on the same clean/distorted test batches."""
    if not pls_variants:
        raise ValueError("At least one fitted PLS variant is required for evaluation.")
    if minimum_training_groups < 1:
        raise ValueError("minimum_training_groups must be positive.")
    scenarios: list[tuple[str, float, int]] = [("clean", 0.0, 2)]
    scenarios.extend(("noise", float(snr), 2) for snr in (500, 1000, 2000, 3000))
    scenarios.extend(
        ("baseline_drift", amplitude, degree)
        for degree in (1, 2, 3)
        for amplitude in (0.01, 0.03, 0.05)
    )
    scenarios.extend(
        ("wavenumber_shift", float(shift), 1)
        for shift in (-3, -2, -1, 1, 2, 3)
    )
    scenarios.extend(
        ("channel_dropout", fraction, 2) for fraction in (0.05, 0.10, 0.20)
    )
    effective_plsr_support = pls_variants[0].effective_ppm_training_support
    if any(
        variant.effective_ppm_training_support != effective_plsr_support
        for variant in pls_variants[1:]
    ):
        raise ValueError("PLSR representations disagree on effective training support.")
    aggregate_regression_ids = {
        int(gas_id)
        for gas_id in regression_ids
        if min(
            variant.effective_ppm_training_support[int(gas_id)]
            for variant in pls_variants
        ) >= minimum_training_groups
    }
    if not aggregate_regression_ids:
        raise ValueError(
            "No regression class meets the common training support floor after "
            "excluding ODS-contaminated PLSR training rows."
        )
    methods = {
        **{f"PLSR_{v.representation}": v for v in pls_variants},
        **{name: model for name, model in neural_models.items()},
    }
    summary_rows: list[dict[str, Any]] = []
    per_gas_rows: list[dict[str, Any]] = []
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for scenario_index, (distortion, severity, degree) in enumerate(scenarios):
        accumulators: dict[str, dict[str, Any]] = {}
        for name in methods:
            thresholds = (
                methods[name].detection_thresholds
                if name.startswith("PLSR_")
                else neural_thresholds[name]
            )
            accumulators[name] = _new_metrics_accumulator(
                len(detection_ids), len(regression_ids), thresholds
            )
        rng = np.random.default_rng(seed + scenario_index)
        for batch in loader:
            raw = batch["spectrum"].numpy().astype(np.float32, copy=False)
            valid = batch["valid_mask"].numpy().astype(bool, copy=False)
            distorted, distorted_valid = distort_batch(
                raw, valid, distortion, severity, rng, drift_degree=degree
            )
            det_target = batch["detection_target"].numpy()
            log_target = batch["concentration_log10"].numpy()
            reg_mask = batch["regression_mask"].numpy() & (
                batch["ods_label_count"].numpy()[:, None] == 0
            )
            for variant in pls_variants:
                name = f"PLSR_{variant.representation}"
                features = variant.preprocessor.transform(distorted, distorted_valid)
                detection_scores = variant.detection_model.predict(features).astype(np.float32)
                transformed_concentration = variant.concentration_model.predict(features)
                predicted_ppm = np.clip(
                    np.power(10.0, transformed_concentration.astype(np.float64)) - 1.0,
                    0.001,
                    100000.0,
                )
                _update_metrics(
                    accumulators[name], det_target, detection_scores, predicted_ppm,
                    log_target, reg_mask
                )
            torch_spectrum = torch.from_numpy(distorted).to(device)
            torch_valid = torch.from_numpy(distorted_valid).to(device)
            normalized = normalize_batch(torch_spectrum, torch_valid, stats, device)
            with torch.no_grad():
                for name, model in neural_models.items():
                    output = model(normalized, torch_valid)
                    scores = torch.sigmoid(output["detection_logits"]).cpu().numpy()
                    prediction_ppm = np.clip(
                        torch.pow(10.0, output["concentration_log10_ppm"]).cpu().numpy(),
                        0.001,
                        100000.0,
                    )
                    _update_metrics(
                        accumulators[name], det_target, scores, prediction_ppm,
                        log_target, reg_mask
                    )
        for name, accumulator in accumulators.items():
            method_ppm_support = (
                effective_plsr_support
                if name.startswith("PLSR_")
                else ppm_training_support
            )
            metrics, rows = _finalize_metrics(
                accumulator, detection_ids, regression_ids, component_names,
                detection_training_support, method_ppm_support,
                effective_plsr_support, aggregate_regression_ids,
            )
            summary_rows.append(
                {
                    "distortion": distortion,
                    "severity": severity,
                    "drift_degree": degree if distortion == "baseline_drift" else None,
                    "method": name,
                    **metrics,
                }
            )
            for row in rows:
                task = "detection" if "F1" in row else "concentration"
                per_gas_rows.append(
                    {
                        "distortion": distortion,
                        "severity": severity,
                        "method": name,
                        "task": task,
                        **row,
                    }
                )
    return summary_rows, per_gas_rows


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty results table: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plsr_variants(path: Path, variants: Sequence[PLSVariant]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        pickle.dump(list(variants), stream, protocol=pickle.HIGHEST_PROTOCOL)
