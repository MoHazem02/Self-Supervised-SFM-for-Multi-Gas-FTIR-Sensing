"""Leakage-safe downstream gas detection and concentration regression."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts.pretrain_pipeline import ChannelStats, normalize_batch
from src.models.encoder import SpectralTransformerEncoder


DEFAULT_F1_THRESHOLD_CANDIDATES = tuple(
    np.unique(
        np.concatenate(
            (
                np.geomspace(1e-4, 0.1, 16),
                np.linspace(0.15, 0.95, 17),
                1.0 - np.geomspace(1e-4, 0.05, 16),
            )
        )
    ).tolist()
)


def read_component_names(path: Path) -> dict[int, str]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("components.json must contain a list of component records.")
    names: dict[int, str] = {}
    for record in records:
        component_id = int(record["component_id"])
        name = str(record["name"])
        if component_id in names:
            raise ValueError(f"Duplicate component_id {component_id} in metadata.")
        names[component_id] = name
    if not names:
        raise ValueError(f"No component records found in {path}.")
    return names


def decode_label_row(
    component_ids: Sequence[int] | np.ndarray,
    component_ppm: Sequence[float] | np.ndarray,
    optical_depth_scale: Sequence[float] | np.ndarray,
    detection_ids: Sequence[int],
    regression_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode presence labels and ppm targets without coercing ODS into ppm."""
    ids = np.asarray(component_ids, dtype=np.int64)
    ppm = np.asarray(component_ppm, dtype=np.float64)
    ods = np.asarray(optical_depth_scale, dtype=np.float64)
    if ids.ndim != 1 or ids.shape != ppm.shape or ids.shape != ods.shape:
        raise ValueError("Component IDs, ppm, and ODS arrays must be equal-length vectors.")
    if np.isfinite(ppm).any() and np.isfinite(ods).any():
        if np.any(np.isfinite(ppm) & np.isfinite(ods)):
            raise ValueError("A label entry cannot contain both ppm and ODS values.")
    if np.any(np.isfinite(ppm) & (ppm <= 0)):
        raise ValueError("Finite ppm labels must be positive.")

    detection_lookup = {int(gas_id): index for index, gas_id in enumerate(detection_ids)}
    regression_lookup = {int(gas_id): index for index, gas_id in enumerate(regression_ids)}
    detection = np.zeros(len(detection_ids), dtype=np.float32)
    concentration_ppm = np.full(len(regression_ids), np.nan, dtype=np.float32)
    for gas_id in np.unique(ids):
        matches = ids == gas_id
        detection_index = detection_lookup.get(int(gas_id))
        if detection_index is not None:
            detection[detection_index] = 1.0
        regression_index = regression_lookup.get(int(gas_id))
        if regression_index is None:
            continue
        gas_ppm = ppm[matches]
        gas_ods = ods[matches]
        if np.isfinite(gas_ods).any():
            continue
        finite_ppm = gas_ppm[np.isfinite(gas_ppm)]
        if finite_ppm.size:
            concentration_ppm[regression_index] = float(finite_ppm.sum())
    regression_mask = np.isfinite(concentration_ppm)
    concentration_log10 = np.zeros_like(concentration_ppm)
    concentration_log10[regression_mask] = np.log10(concentration_ppm[regression_mask])
    return detection, concentration_log10, regression_mask


def find_eligible_labeled_groups(
    files: Sequence[Path], train_group_ids: set[int]
) -> np.ndarray:
    """Return training groups with labels on all three spectra, including ODS labels."""
    if not train_group_ids:
        raise ValueError("Training group split is empty.")
    train_ids = np.fromiter(train_group_ids, dtype=np.int64)
    train_lookup = np.zeros(int(train_ids.max()) + 1, dtype=np.bool_)
    train_lookup[train_ids] = True
    per_group_labeled_rows: dict[int, int] = {}
    for path in files:
        with h5py.File(path, "r") as handle:
            group_ids = np.asarray(handle["group_id"][:], dtype=np.int64)
            offsets = np.asarray(handle["component_offsets"][:], dtype=np.int64)
        row_has_label = np.diff(offsets) > 0
        selected = group_ids < train_lookup.size
        selected_rows = np.zeros(group_ids.shape, dtype=np.bool_)
        selected_rows[selected] = train_lookup[group_ids[selected]]
        labeled_groups, counts = np.unique(group_ids[selected_rows & row_has_label], return_counts=True)
        for group_id, count in zip(labeled_groups.tolist(), counts.tolist()):
            per_group_labeled_rows[group_id] = per_group_labeled_rows.get(group_id, 0) + count
    eligible = np.asarray(
        sorted(group_id for group_id, count in per_group_labeled_rows.items() if count == 3),
        dtype=np.int64,
    )
    if eligible.size == 0:
        raise ValueError("No training groups have labels on all three spectra.")
    return eligible


def sample_labeled_groups(
    eligible_group_ids: Sequence[int], fraction: float = 0.1, seed: int = 42
) -> np.ndarray:
    """Sample floor(fraction * eligible groups) from sorted IDs without replacement."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1].")
    eligible = np.unique(np.asarray(eligible_group_ids, dtype=np.int64))
    sample_count = int(np.floor(fraction * eligible.size))
    if sample_count <= 0:
        raise ValueError("The requested fraction selected zero labeled groups.")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eligible, size=sample_count, replace=False))


def sample_validation_groups(
    validation_group_ids: Sequence[int], fraction: float = 0.1, seed: int = 2028
) -> np.ndarray:
    """Deterministically sample validation groups for inexpensive epoch monitoring."""
    groups = np.unique(np.asarray(validation_group_ids, dtype=np.int64))
    if groups.size == 0:
        raise ValueError("validation_group_ids must not be empty.")
    return sample_labeled_groups(groups, fraction=fraction, seed=seed)


def summarize_training_support(
    files: Sequence[Path],
    selected_group_ids: Sequence[int],
    component_ids: Sequence[int],
) -> dict[str, dict[int, int]]:
    """Count class support in unique selected training groups, never augmented rows."""
    selected = np.asarray(sorted(set(int(value) for value in selected_group_ids)), dtype=np.int64)
    if selected.size == 0:
        raise ValueError("selected_group_ids must not be empty.")
    detection_groups = {int(gas_id): set() for gas_id in component_ids}
    ppm_groups = {int(gas_id): set() for gas_id in component_ids}
    for path in files:
        with h5py.File(path, "r") as handle:
            group_ids = np.asarray(handle["group_id"][:], dtype=np.int64)
        rows = np.flatnonzero(np.isin(group_ids, selected))
        if rows.size == 0:
            continue
        run_starts = np.r_[0, np.flatnonzero(np.diff(rows) > 1) + 1]
        run_ends = np.r_[run_starts[1:], rows.size]
        with h5py.File(path, "r") as handle:
            offsets_dataset = handle["component_offsets"]
            ids_dataset = handle["component_ids"]
            ppm_dataset = handle["component_ppm"]
            ods_dataset = handle["optical_depth_scale"]
            for run_start, run_end in zip(run_starts.tolist(), run_ends.tolist()):
                first_row = int(rows[run_start])
                stop_row = int(rows[run_end - 1]) + 1
                offsets = np.asarray(
                    offsets_dataset[first_row : stop_row + 1], dtype=np.int64
                )
                label_start, label_end = int(offsets[0]), int(offsets[-1])
                label_ids = np.asarray(ids_dataset[label_start:label_end], dtype=np.int64)
                label_ppm = np.asarray(ppm_dataset[label_start:label_end], dtype=np.float64)
                label_ods = np.asarray(ods_dataset[label_start:label_end], dtype=np.float64)
                for row in rows[run_start:run_end].tolist():
                    local_index = int(row) - first_row
                    start = int(offsets[local_index]) - label_start
                    end = int(offsets[local_index + 1]) - label_start
                    if start == end:
                        continue
                    group_id = int(group_ids[row])
                    ids = label_ids[start:end]
                    ppm = label_ppm[start:end]
                    ods = label_ods[start:end]
                    if np.any(np.isfinite(ppm) & np.isfinite(ods)):
                        raise ValueError(f"Found overlapping ppm/ODS labels in group {group_id}.")
                    for gas_id in np.unique(ids):
                        gas_id = int(gas_id)
                        if gas_id not in detection_groups:
                            raise ValueError(f"Unknown component_id {gas_id} in selected training labels.")
                        detection_groups[gas_id].add(group_id)
                        entries = ids == gas_id
                        if np.all(np.isfinite(ppm[entries])) and np.all(np.isnan(ods[entries])):
                            if np.all(ppm[entries] > 0):
                                ppm_groups[gas_id].add(group_id)
    return {
        "detection_group_counts": {gas_id: len(groups) for gas_id, groups in detection_groups.items()},
        "ppm_group_counts": {gas_id: len(groups) for gas_id, groups in ppm_groups.items()},
    }


def select_supported_classes(
    support: dict[str, dict[int, int]], minimum_training_groups: int
) -> dict[str, Any]:
    if minimum_training_groups <= 0:
        raise ValueError("minimum_training_groups must be positive.")
    det_counts = support["detection_group_counts"]
    ppm_counts = support["ppm_group_counts"]
    det_ids = sorted(gas_id for gas_id, count in det_counts.items() if count >= minimum_training_groups)
    reg_ids = sorted(gas_id for gas_id, count in ppm_counts.items() if count >= minimum_training_groups)
    if not det_ids:
        raise ValueError("No gas classes meet the training support threshold for detection.")
    return {
        "detection_ids": det_ids,
        "regression_ids": reg_ids,
        "excluded_detection": [
            {"component_id": gas_id, "training_group_support": count}
            for gas_id, count in sorted(det_counts.items())
            if count < minimum_training_groups
        ],
        "excluded_regression": [
            {"component_id": gas_id, "training_ppm_group_support": count}
            for gas_id, count in sorted(ppm_counts.items())
            if count < minimum_training_groups
        ],
        "minimum_training_groups": minimum_training_groups,
    }


class LabeledSpectraDataset(Dataset[dict[str, torch.Tensor]]):
    """Lazy HDF5 dataset for labeled rows from an explicit group set."""

    def __init__(
        self,
        files: Sequence[Path],
        group_ids: Sequence[int] | set[int],
        detection_ids: Sequence[int],
        regression_ids: Sequence[int],
    ) -> None:
        self.files = tuple(Path(path) for path in sorted(files))
        self.detection_ids = tuple(int(value) for value in detection_ids)
        self.regression_ids = tuple(int(value) for value in regression_ids)
        if not self.files:
            raise FileNotFoundError("No HDF5 spectrum files supplied.")
        if not self.detection_ids:
            raise ValueError("At least one supported gas is required for detection.")
        self.selected_groups = set(int(value) for value in group_ids)
        if not self.selected_groups:
            raise ValueError("group_ids must not be empty.")
        file_indices: list[np.ndarray] = []
        row_indices: list[np.ndarray] = []
        indexed_group_ids: list[np.ndarray] = []
        group_array = np.asarray(sorted(self.selected_groups), dtype=np.int64)
        for file_index, path in enumerate(self.files):
            with h5py.File(path, "r") as handle:
                groups = np.asarray(handle["group_id"][:], dtype=np.int64)
                offsets = np.asarray(handle["component_offsets"][:], dtype=np.int64)
            selected_rows = np.flatnonzero(np.isin(groups, group_array) & (np.diff(offsets) > 0))
            if selected_rows.size:
                file_indices.append(np.full(selected_rows.size, file_index, dtype=np.uint16))
                row_indices.append(selected_rows.astype(np.uint32, copy=False))
                indexed_group_ids.append(groups[selected_rows])
        if not row_indices:
            raise ValueError("No labeled rows match the requested groups.")
        self.file_indices = np.concatenate(file_indices)
        self.row_indices = np.concatenate(row_indices)
        self.group_ids = np.concatenate(indexed_group_ids)
        self._handles: dict[int, h5py.File] = {}

    def __len__(self) -> int:
        return int(self.row_indices.size)

    def subset_groups(self, group_ids: Sequence[int] | set[int]) -> "LabeledSpectraDataset":
        """Create a row-index subset without rescanning HDF5 metadata."""
        selected = set(int(value) for value in group_ids)
        if not selected or not selected.issubset(self.selected_groups):
            raise ValueError("Subset groups must be a non-empty subset of this dataset.")
        row_mask = np.isin(self.group_ids, np.asarray(sorted(selected), dtype=np.int64))
        if not row_mask.any():
            raise ValueError("No labeled rows match the requested subset groups.")
        subset = object.__new__(type(self))
        subset.files = self.files
        subset.detection_ids = self.detection_ids
        subset.regression_ids = self.regression_ids
        subset.selected_groups = selected
        subset.file_indices = self.file_indices[row_mask]
        subset.row_indices = self.row_indices[row_mask]
        subset.group_ids = self.group_ids[row_mask]
        subset._handles = {}
        return subset

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def _handle(self, file_index: int) -> h5py.File:
        handle = self._handles.get(file_index)
        if handle is None:
            handle = h5py.File(self.files[file_index], "r")
            self._handles[file_index] = handle
        return handle

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        file_index = int(self.file_indices[index])
        row_index = int(self.row_indices[index])
        handle = self._handle(file_index)
        spectrum = np.asarray(handle["spectra"][row_index], dtype=np.float32)
        valid_mask = np.asarray(handle["valid_mask"][row_index], dtype=np.bool_)
        spectrum[~valid_mask] = 0.0
        offsets = handle["component_offsets"]
        start, end = int(offsets[row_index]), int(offsets[row_index + 1])
        ids = np.asarray(handle["component_ids"][start:end], dtype=np.int64)
        ppm = np.asarray(handle["component_ppm"][start:end], dtype=np.float64)
        ods = np.asarray(handle["optical_depth_scale"][start:end], dtype=np.float64)
        detection, concentration_log10, regression_mask = decode_label_row(
            ids, ppm, ods, self.detection_ids, self.regression_ids
        )
        return {
            "spectrum": torch.from_numpy(spectrum),
            "valid_mask": torch.from_numpy(valid_mask),
            "group_id": torch.tensor(int(handle["group_id"][row_index]), dtype=torch.long),
            "detection_target": torch.from_numpy(detection),
            "concentration_log10": torch.from_numpy(concentration_log10),
            "regression_mask": torch.from_numpy(regression_mask),
            "ppm_label_count": torch.tensor(int(np.isfinite(ppm).sum()), dtype=torch.long),
            "ods_label_count": torch.tensor(int(np.isfinite(ods).sum()), dtype=torch.long),
        }

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


def make_encoder(model_config: dict[str, Any]) -> SpectralTransformerEncoder:
    return SpectralTransformerEncoder(
        num_channels=int(model_config["num_channels"]),
        patch_size=int(model_config["patch_size"]),
        embed_dim=int(model_config["embed_dim"]),
        num_heads=int(model_config["num_heads"]),
        num_layers=int(model_config["num_layers"]),
        ffn_dim=int(model_config["ffn_dim"]),
        dropout=float(model_config["dropout"]),
    )


def load_pretrained_encoder(
    encoder: SpectralTransformerEncoder, checkpoint_path: Path
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Pretrained encoder checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_state = checkpoint.get("model")
    if not isinstance(model_state, dict):
        raise ValueError(f"Checkpoint has no MAE 'model' state dict: {checkpoint_path}")
    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in model_state.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        raise ValueError(f"No encoder.* weights found in checkpoint: {checkpoint_path}")
    encoder.load_state_dict(encoder_state, strict=True)
    return checkpoint


class DownstreamModel(nn.Module):
    """Shared multi-task model used for frozen-pretrained and scratch baselines."""

    def __init__(
        self,
        encoder: SpectralTransformerEncoder,
        detection_classes: int,
        regression_classes: int,
        freeze_encoder: bool,
        head_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = bool(freeze_encoder)
        dimension = encoder.output_dim
        self.detection_head = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(dimension, detection_classes),
        )
        self.regression_head = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(dimension, regression_classes),
        )
        if self.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode: bool = True) -> "DownstreamModel":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(
        self, spectrum: torch.Tensor, valid_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        encoded = self.encoder(spectrum, valid_mask)
        features = self.encoder.pool(encoded, valid_mask)
        if self.freeze_encoder:
            features = features.detach()
        return {
            "detection_logits": self.detection_head(features),
            "concentration_log10_ppm": self.regression_head(features),
            "features": features,
        }


def multitask_loss(
    output: dict[str, torch.Tensor],
    detection_target: torch.Tensor,
    concentration_log10: torch.Tensor,
    regression_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    detection_logits = output["detection_logits"]
    regression_prediction = output["concentration_log10_ppm"]
    if detection_logits.shape != detection_target.shape:
        raise ValueError("Detection logits and targets must have matching shapes.")
    if regression_prediction.shape != concentration_log10.shape or regression_mask.shape != concentration_log10.shape:
        raise ValueError("Regression prediction, target, and mask shapes must match.")
    detection_loss = nn.functional.binary_cross_entropy_with_logits(
        detection_logits, detection_target.float()
    )
    mask = regression_mask.bool()
    if mask.any():
        regression_loss = (regression_prediction[mask] - concentration_log10[mask]).square().mean()
    else:
        regression_loss = regression_prediction.sum() * 0.0
    return detection_loss + regression_loss, detection_loss, regression_loss


def _move_batch(
    batch: dict[str, torch.Tensor], stats: ChannelStats, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = batch["valid_mask"].to(device, non_blocking=True)
    spectrum = normalize_batch(batch["spectrum"], valid, stats, device)
    detection_target = batch["detection_target"].to(device, non_blocking=True)
    concentration_log10 = batch["concentration_log10"].to(device, non_blocking=True)
    regression_mask = batch["regression_mask"].to(device, non_blocking=True)
    return spectrum, valid, detection_target, concentration_log10, regression_mask


def _atomic_torch_save(state: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(state, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def train_downstream_model(
    model: DownstreamModel,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    stats: ChannelStats,
    config: dict[str, Any],
    checkpoint_dir: Path,
    device: torch.device,
) -> dict[str, list[float]]:
    """Train one variant on CUDA and select the best epoch by validation loss."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Downstream model training requires an available CUDA device.")
    if len(train_loader.dataset) == 0 or len(validation_loader.dataset) == 0:
        raise ValueError("Training and validation datasets must not be empty.")
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(config.get("mixed_precision", True))
    )
    history: dict[str, list[float]] = {
        "train_detection_loss": [],
        "train_regression_loss": [],
        "val_detection_loss": [],
        "val_regression_loss": [],
        "val_total_loss": [],
    }
    best_val = float("inf")
    best_epoch = 0
    patience = int(config.get("early_stopping_patience", config["epochs"]))
    stale_epochs = 0

    for epoch in range(int(config["epochs"])):
        model.train()
        train_det_sum = train_det_count = 0
        train_reg_sum = train_reg_count = 0
        for batch in train_loader:
            spectrum, valid, detection_target, concentration_log10, regression_mask = _move_batch(
                batch, stats, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", enabled=bool(config.get("mixed_precision", True))
            ):
                output = model(spectrum, valid)
                loss, detection_loss, regression_loss = multitask_loss(
                    output, detection_target, concentration_log10, regression_mask
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite downstream loss in epoch {epoch + 1}.")
            scaler.scale(loss).backward()
            if config.get("grad_clip_norm") is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    (parameter for parameter in model.parameters() if parameter.requires_grad),
                    float(config["grad_clip_norm"]),
                )
            scaler.step(optimizer)
            scaler.update()
            det_count = detection_target.numel()
            reg_count = int(regression_mask.sum().item())
            train_det_sum += float(detection_loss.detach()) * det_count
            train_det_count += det_count
            train_reg_sum += float(regression_loss.detach()) * reg_count
            train_reg_count += reg_count

        validation = _evaluate_validation_loss(model, validation_loader, stats, device)
        history["train_detection_loss"].append(train_det_sum / max(train_det_count, 1))
        history["train_regression_loss"].append(train_reg_sum / max(train_reg_count, 1))
        history["val_detection_loss"].append(validation["detection_loss"])
        history["val_regression_loss"].append(validation["regression_loss"])
        history["val_total_loss"].append(validation["total_loss"])
        improved = validation["total_loss"] < best_val
        if improved:
            best_val = validation["total_loss"]
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1
        state = {
            "completed_epoch": epoch + 1,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "config": config,
        }
        _atomic_torch_save(state, checkpoint_dir / "latest.pt")
        if improved:
            _atomic_torch_save(state, checkpoint_dir / "best.pt")
        (checkpoint_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(
            f"epoch {epoch + 1}/{config['epochs']}: "
            f"train det={history['train_detection_loss'][-1]:.5f}, "
            f"train reg={history['train_regression_loss'][-1]:.5f}, "
            f"val={validation['total_loss']:.5f}"
        )
        if stale_epochs >= patience:
            break

    best_state = torch.load(checkpoint_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    model.eval()
    return history


def _evaluate_validation_loss(
    model: DownstreamModel,
    loader: DataLoader,
    stats: ChannelStats,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    detection_sum = 0.0
    detection_count = 0
    regression_sum = 0.0
    regression_count = 0
    with torch.no_grad():
        for batch in loader:
            spectrum, valid, detection_target, concentration_log10, regression_mask = _move_batch(
                batch, stats, device
            )
            output = model(spectrum, valid)
            det_loss = nn.functional.binary_cross_entropy_with_logits(
                output["detection_logits"], detection_target.float(), reduction="sum"
            )
            detection_sum += float(det_loss)
            detection_count += detection_target.numel()
            mask = regression_mask.bool()
            if mask.any():
                regression_sum += float(
                    (output["concentration_log10_ppm"][mask] - concentration_log10[mask])
                    .square()
                    .sum()
                )
                regression_count += int(mask.sum().item())
    if detection_count == 0:
        raise RuntimeError("Validation contained no detection labels.")
    detection_loss = detection_sum / detection_count
    regression_loss = regression_sum / max(regression_count, 1)
    return {
        "detection_loss": detection_loss,
        "regression_loss": regression_loss,
        "total_loss": detection_loss + regression_loss,
    }


def collect_predictions(
    model: DownstreamModel,
    loader: DataLoader,
    stats: ChannelStats,
    thresholds: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    outputs: dict[str, list[np.ndarray]] = {
        "group_id": [],
        "detection_target": [],
        "detection_probability": [],
        "detection_prediction": [],
        "concentration_log10_target": [],
        "regression_mask": [],
        "concentration_log10_prediction": [],
        "ppm_label_count": [],
        "ods_label_count": [],
    }
    thresholds = np.asarray(thresholds, dtype=np.float32)
    if thresholds.ndim != 1:
        raise ValueError("thresholds must be a one-dimensional vector.")
    with torch.no_grad():
        for batch in loader:
            spectrum, valid, detection_target, concentration_log10, regression_mask = _move_batch(
                batch, stats, device
            )
            output = model(spectrum, valid)
            probabilities = torch.sigmoid(output["detection_logits"]).cpu().numpy()
            if probabilities.shape[1] != thresholds.size:
                raise ValueError("Threshold count must match detection output classes.")
            outputs["group_id"].append(batch["group_id"].numpy())
            outputs["detection_target"].append(detection_target.cpu().numpy().astype(np.uint8))
            outputs["detection_probability"].append(probabilities.astype(np.float32))
            outputs["detection_prediction"].append(
                (probabilities >= thresholds[None, :]).astype(np.uint8)
            )
            outputs["concentration_log10_target"].append(
                concentration_log10.cpu().numpy().astype(np.float32)
            )
            outputs["regression_mask"].append(regression_mask.cpu().numpy().astype(np.uint8))
            outputs["concentration_log10_prediction"].append(
                output["concentration_log10_ppm"].cpu().numpy().astype(np.float32)
            )
            outputs["ppm_label_count"].append(batch["ppm_label_count"].numpy())
            outputs["ods_label_count"].append(batch["ods_label_count"].numpy())
    if not outputs["group_id"]:
        raise ValueError("Prediction loader yielded no samples.")
    return {key: np.concatenate(values, axis=0) for key, values in outputs.items()}


def select_f1_thresholds(
    probabilities: np.ndarray,
    targets: np.ndarray,
    candidates: Sequence[float] = DEFAULT_F1_THRESHOLD_CANDIDATES,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.uint8)
    if probabilities.shape != targets.shape or probabilities.ndim != 2:
        raise ValueError("Validation probabilities and targets must have matching 2D shapes.")
    candidate_values = np.unique(np.asarray(candidates, dtype=np.float32))
    if candidate_values.size == 0 or np.any((candidate_values <= 0) | (candidate_values >= 1)):
        raise ValueError("Threshold candidates must be non-empty values strictly between 0 and 1.")
    thresholds = np.full(probabilities.shape[1], 0.5, dtype=np.float32)
    reports: list[dict[str, Any]] = []
    for index in range(probabilities.shape[1]):
        truth = targets[:, index].astype(bool)
        if not truth.any() or truth.all():
            reports.append({"threshold": 0.5, "validation_threshold_status": "fallback_single_class"})
            continue
        best_f1 = -1.0
        best_threshold = 0.5
        for threshold in candidate_values:
            prediction = probabilities[:, index] >= threshold
            tp = int(np.logical_and(truth, prediction).sum())
            fp = int(np.logical_and(~truth, prediction).sum())
            fn = int(np.logical_and(truth, ~prediction).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best_f1 or (f1 == best_f1 and abs(threshold - 0.5) < abs(best_threshold - 0.5)):
                best_f1, best_threshold = float(f1), float(threshold)
        thresholds[index] = np.float32(best_threshold)
        reports.append(
            {
                "threshold": float(thresholds[index]),
                "validation_f1": best_f1,
                "validation_threshold_status": (
                    "selected_at_lower_search_boundary"
                    if best_threshold == float(candidate_values.min())
                    else "selected_at_upper_search_boundary"
                    if best_threshold == float(candidate_values.max())
                    else "selected"
                ),
            }
        )
    return thresholds, reports


def select_f1_thresholds_streaming(
    model: DownstreamModel,
    loader: DataLoader,
    stats: ChannelStats,
    device: torch.device,
    candidates: Sequence[float] = DEFAULT_F1_THRESHOLD_CANDIDATES,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Choose per-gas F1 thresholds on validation batches without retaining logits."""
    candidate_values = np.unique(np.asarray(candidates, dtype=np.float32))
    if candidate_values.size == 0 or np.any((candidate_values <= 0) | (candidate_values >= 1)):
        raise ValueError("Threshold candidates must be non-empty values strictly between 0 and 1.")
    model.eval()
    class_count = model.detection_head[-1].out_features
    tp = np.zeros((candidate_values.size, class_count), dtype=np.int64)
    fp = np.zeros_like(tp)
    fn = np.zeros_like(tp)
    positive_count = np.zeros(class_count, dtype=np.int64)
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            spectrum, valid, target, _, _ = _move_batch(batch, stats, device)
            probabilities = torch.sigmoid(model(spectrum, valid)["detection_logits"]).cpu().numpy()
            truth = target.cpu().numpy().astype(bool)
            if probabilities.shape != truth.shape:
                raise ValueError("Validation detection outputs and labels have different shapes.")
            if not np.isfinite(probabilities).all():
                raise RuntimeError("Validation model produced non-finite detection probabilities.")
            positive_count += truth.sum(axis=0)
            sample_count += truth.shape[0]
            for index, threshold in enumerate(candidate_values):
                predicted = probabilities >= threshold
                tp[index] += np.logical_and(predicted, truth).sum(axis=0)
                fp[index] += np.logical_and(predicted, ~truth).sum(axis=0)
                fn[index] += np.logical_and(~predicted, truth).sum(axis=0)
    if sample_count == 0:
        raise ValueError("Validation loader yielded no labeled samples.")
    thresholds = np.full(class_count, 0.5, dtype=np.float32)
    reports: list[dict[str, Any]] = []
    for class_index in range(class_count):
        if positive_count[class_index] == 0 or positive_count[class_index] == sample_count:
            reports.append(
                {"threshold": 0.5, "validation_threshold_status": "fallback_single_class"}
            )
            continue
        f1_values = 2 * tp[:, class_index] / np.maximum(
            2 * tp[:, class_index] + fp[:, class_index] + fn[:, class_index], 1
        )
        best = int(np.argmax(f1_values))
        best_score = float(f1_values[best])
        tied = np.flatnonzero(f1_values == best_score)
        best = int(tied[np.argmin(np.abs(candidate_values[tied] - 0.5))])
        thresholds[class_index] = float(candidate_values[best])
        reports.append(
            {
                "threshold": float(candidate_values[best]),
                "validation_f1": best_score,
                "validation_threshold_status": (
                    "selected_at_lower_search_boundary"
                    if candidate_values[best] == candidate_values.min()
                    else "selected_at_upper_search_boundary"
                    if candidate_values[best] == candidate_values.max()
                    else "selected"
                ),
            }
        )
    return thresholds, reports


def evaluate_predictions(
    predictions: dict[str, np.ndarray],
    detection_ids: Sequence[int],
    regression_ids: Sequence[int],
    component_names: dict[int, str],
    minimum_training_groups: int,
) -> dict[str, Any]:
    truth = predictions["detection_target"].astype(bool)
    predicted = predictions["detection_prediction"].astype(bool)
    if truth.shape != predicted.shape or truth.shape[1] != len(detection_ids):
        raise ValueError("Detection prediction dimensions do not match detection IDs.")
    per_gas_detection: list[dict[str, Any]] = []
    totals = np.zeros(3, dtype=np.int64)
    for index, gas_id in enumerate(detection_ids):
        actual = truth[:, index]
        guess = predicted[:, index]
        tp = int(np.logical_and(actual, guess).sum())
        fp = int(np.logical_and(~actual, guess).sum())
        fn = int(np.logical_and(actual, ~guess).sum())
        totals += (tp, fp, fn)
        per_gas_detection.append(
            {
                "component_id": int(gas_id),
                "name": component_names.get(int(gas_id), f"component_{gas_id}"),
                "sample_count": int(actual.size),
                "positive_count": int(actual.sum()),
                "precision": tp / max(tp + fp, 1),
                "recall": tp / max(tp + fn, 1),
                "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            }
        )
    tp, fp, fn = (int(value) for value in totals)
    per_gas_regression: list[dict[str, Any]] = []
    reg_mask = predictions["regression_mask"].astype(bool)
    log_truth = predictions["concentration_log10_target"]
    log_prediction = predictions["concentration_log10_prediction"]
    if log_truth.shape != log_prediction.shape or log_truth.shape != reg_mask.shape:
        raise ValueError("Regression outputs and masks must have matching shapes.")
    for index, gas_id in enumerate(regression_ids):
        mask = reg_mask[:, index]
        count = int(mask.sum())
        row: dict[str, Any] = {
            "component_id": int(gas_id),
            "name": component_names.get(int(gas_id), f"component_{gas_id}"),
            "ppm_sample_count": count,
            "mae_ppm": None,
            "r2": None,
            "r2_status": "insufficient_support",
        }
        if count:
            target_ppm = 10.0 ** log_truth[mask, index].astype(np.float64)
            estimate_ppm = 10.0 ** np.clip(
                log_prediction[mask, index].astype(np.float64), -3.0, 5.0
            )
            row["mae_ppm"] = float(np.mean(np.abs(target_ppm - estimate_ppm)))
            if count >= 2:
                total = float(np.square(target_ppm - target_ppm.mean()).sum())
                if total > 0:
                    row["r2"] = float(
                        1.0 - np.square(target_ppm - estimate_ppm).sum() / total
                    )
                    row["r2_status"] = "computed"
                else:
                    row["r2_status"] = "constant_targets"
        per_gas_regression.append(row)
    macro_f1 = float(np.mean([row["f1"] for row in per_gas_detection]))
    return {
        "sample_count": int(truth.shape[0]),
        "label_eligibility": {
            "detection_labeled_sample_count": int(truth.shape[0]),
            "samples_with_any_ppm_entry": int((predictions["ppm_label_count"] > 0).sum()),
            "samples_with_any_ods_entry": int((predictions["ods_label_count"] > 0).sum()),
            "ppm_label_entry_count": int(predictions["ppm_label_count"].sum()),
            "ods_label_entry_count": int(predictions["ods_label_count"].sum()),
        },
        "detection": {
            "evaluated_class_count": len(detection_ids),
            "macro_f1": macro_f1,
            "micro_f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "per_gas": per_gas_detection,
        },
        "concentration": {
            "evaluated_class_count": len(regression_ids),
            "ppm_eligible_sample_count": int(reg_mask.any(axis=1).sum()),
            "ppm_target_count": int(reg_mask.sum()),
            "prediction_ppm_range": [0.001, 100000.0],
            "prediction_range_note": "Reported ppm estimates are clipped to the dataset's observed label range.",
            "per_gas": per_gas_regression,
        },
        "aggregate_support_rule": (
            f"Only classes with at least {minimum_training_groups} distinct positive "
            "training groups (detection) or distinct ppm-labeled training groups "
            "(regression) are included; support is computed from the selected labeled "
            "training subset only."
        ),
    }


def evaluate_test_and_save_predictions(
    model: DownstreamModel,
    loader: DataLoader,
    stats: ChannelStats,
    thresholds: np.ndarray,
    detection_ids: Sequence[int],
    regression_ids: Sequence[int],
    component_names: dict[int, str],
    minimum_training_groups: int,
    output_dir: Path,
    device: torch.device,
    shard_size: int = 4096,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate once and persist bounded compressed prediction shards."""
    if shard_size <= 0:
        raise ValueError("shard_size must be positive.")
    thresholds = np.asarray(thresholds, dtype=np.float32)
    if thresholds.shape != (len(detection_ids),):
        raise ValueError("Threshold count must match detection IDs.")
    output_dir = Path(output_dir)
    prediction_dir = output_dir / "test_predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    det_tp = np.zeros(len(detection_ids), dtype=np.int64)
    det_fp = np.zeros_like(det_tp)
    det_fn = np.zeros_like(det_tp)
    reg_count = np.zeros(len(regression_ids), dtype=np.int64)
    reg_abs_error = np.zeros(len(regression_ids), dtype=np.float64)
    reg_squared_error = np.zeros(len(regression_ids), dtype=np.float64)
    reg_target_sum = np.zeros(len(regression_ids), dtype=np.float64)
    reg_target_squared_sum = np.zeros(len(regression_ids), dtype=np.float64)
    sample_count = 0
    samples_with_ppm = 0
    samples_with_ods = 0
    ppm_label_count = 0
    ods_label_count = 0
    shard_files: list[str] = []
    pending: dict[str, list[np.ndarray]] = {
        "group_id": [],
        "detection_target": [],
        "detection_probability": [],
        "detection_prediction": [],
        "concentration_log10_target": [],
        "regression_mask": [],
        "concentration_log10_prediction": [],
        "ppm_label_count": [],
        "ods_label_count": [],
    }
    pending_count = 0

    def flush_shard() -> None:
        nonlocal pending_count
        if pending_count == 0:
            return
        shard_index = len(shard_files)
        filename = f"part_{shard_index:05d}.npz"
        shard_path = prediction_dir / filename
        values = {key: np.concatenate(parts, axis=0) for key, parts in pending.items()}
        values["detection_probability"] = values["detection_probability"].astype(np.float16)
        values["concentration_log10_target"] = values["concentration_log10_target"].astype(np.float16)
        values["concentration_log10_prediction"] = values["concentration_log10_prediction"].astype(np.float16)
        np.savez_compressed(shard_path, **values)
        shard_files.append(str(Path("test_predictions") / filename))
        for parts in pending.values():
            parts.clear()
        pending_count = 0

    with torch.no_grad():
        for batch in loader:
            spectrum, valid, target, log_target, regression_mask = _move_batch(
                batch, stats, device
            )
            output = model(spectrum, valid)
            probability = torch.sigmoid(output["detection_logits"]).cpu().numpy()
            truth = target.cpu().numpy().astype(bool)
            prediction = probability >= thresholds[None, :]
            if not np.isfinite(probability).all():
                raise RuntimeError("Test model produced non-finite detection probabilities.")
            det_tp += np.logical_and(prediction, truth).sum(axis=0)
            det_fp += np.logical_and(prediction, ~truth).sum(axis=0)
            det_fn += np.logical_and(~prediction, truth).sum(axis=0)

            log_truth = log_target.cpu().numpy().astype(np.float64)
            log_prediction = output["concentration_log10_ppm"].cpu().numpy().astype(np.float64)
            regression_valid = regression_mask.cpu().numpy().astype(bool)
            if regression_valid.any():
                selected_truth = log_truth[regression_valid]
                selected_prediction = log_prediction[regression_valid]
                if not np.isfinite(selected_truth).all() or not np.isfinite(selected_prediction).all():
                    raise RuntimeError("Test model produced non-finite concentration estimates/targets.")
                target_ppm = 10.0 ** selected_truth
                estimate_ppm = 10.0 ** np.clip(selected_prediction, -3.0, 5.0)
                _, class_indices = np.where(regression_valid)
                errors = estimate_ppm - target_ppm
                np.add.at(reg_count, class_indices, 1)
                np.add.at(reg_abs_error, class_indices, np.abs(errors))
                np.add.at(reg_squared_error, class_indices, np.square(errors))
                np.add.at(reg_target_sum, class_indices, target_ppm)
                np.add.at(reg_target_squared_sum, class_indices, np.square(target_ppm))

            groups = batch["group_id"].numpy()
            ppm_counts = batch["ppm_label_count"].numpy()
            ods_counts = batch["ods_label_count"].numpy()
            sample_count += truth.shape[0]
            samples_with_ppm += int((ppm_counts > 0).sum())
            samples_with_ods += int((ods_counts > 0).sum())
            ppm_label_count += int(ppm_counts.sum())
            ods_label_count += int(ods_counts.sum())
            shard_arrays = {
                "group_id": groups,
                "detection_target": truth.astype(np.uint8),
                "detection_probability": probability.astype(np.float32),
                "detection_prediction": prediction.astype(np.uint8),
                "concentration_log10_target": log_target.cpu().numpy().astype(np.float32),
                "regression_mask": regression_valid.astype(np.uint8),
                "concentration_log10_prediction": log_prediction.astype(np.float32),
                "ppm_label_count": ppm_counts,
                "ods_label_count": ods_counts,
            }
            for key, value in shard_arrays.items():
                pending[key].append(value)
            pending_count += truth.shape[0]
            if pending_count >= shard_size:
                flush_shard()
    flush_shard()
    if sample_count == 0:
        raise ValueError("Test loader yielded no labeled samples.")

    detection_rows: list[dict[str, Any]] = []
    for index, gas_id in enumerate(detection_ids):
        tp, fp, fn = int(det_tp[index]), int(det_fp[index]), int(det_fn[index])
        detection_rows.append(
            {
                "component_id": int(gas_id),
                "name": component_names.get(int(gas_id), f"component_{gas_id}"),
                "sample_count": sample_count,
                "positive_count": tp + fn,
                "precision": tp / max(tp + fp, 1),
                "recall": tp / max(tp + fn, 1),
                "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            }
        )
    macro_f1 = float(np.mean([row["f1"] for row in detection_rows]))
    total_tp, total_fp, total_fn = int(det_tp.sum()), int(det_fp.sum()), int(det_fn.sum())
    regression_rows: list[dict[str, Any]] = []
    for index, gas_id in enumerate(regression_ids):
        count = int(reg_count[index])
        row: dict[str, Any] = {
            "component_id": int(gas_id),
            "name": component_names.get(int(gas_id), f"component_{gas_id}"),
            "ppm_sample_count": count,
            "mae_ppm": float(reg_abs_error[index] / count) if count else None,
            "r2": None,
            "r2_status": "insufficient_support",
        }
        if count >= 2:
            total_variance = reg_target_squared_sum[index] - (
                reg_target_sum[index] ** 2 / count
            )
            if total_variance > 0:
                row["r2"] = float(1.0 - reg_squared_error[index] / total_variance)
                row["r2_status"] = "computed"
            else:
                row["r2_status"] = "constant_targets"
        regression_rows.append(row)
    metrics = {
        "sample_count": sample_count,
        "label_eligibility": {
            "detection_labeled_sample_count": sample_count,
            "samples_with_any_ppm_entry": samples_with_ppm,
            "samples_with_any_ods_entry": samples_with_ods,
            "ppm_label_entry_count": ppm_label_count,
            "ods_label_entry_count": ods_label_count,
        },
        "detection": {
            "evaluated_class_count": len(detection_ids),
            "macro_f1": macro_f1,
            "micro_f1": 2 * total_tp / max(2 * total_tp + total_fp + total_fn, 1),
            "per_gas": detection_rows,
        },
        "concentration": {
            "evaluated_class_count": len(regression_ids),
            "ppm_eligible_sample_count": samples_with_ppm,
            "ppm_target_count": int(reg_count.sum()),
            "prediction_ppm_range": [0.001, 100000.0],
            "prediction_range_note": "Reported ppm estimates are clipped to the dataset's observed label range.",
            "per_gas": regression_rows,
        },
        "aggregate_support_rule": (
            f"Only classes with at least {minimum_training_groups} distinct positive "
            "training groups (detection) or distinct ppm-labeled training groups "
            "(regression) are included; support is computed from the selected labeled "
            "training subset only."
        ),
    }
    manifest = {
        "sample_count": sample_count,
        "shard_count": len(shard_files),
        "shards": shard_files,
        "probability_dtype": "float16",
        "concentration_log10_dtype": "float16",
        "targets_and_masks_dtype": "uint8",
    }
    save_json(prediction_dir / "manifest.json", manifest)
    return metrics, manifest


def save_json(path: Path, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def save_json_once(path: Path, payload: Any) -> None:
    """Persist a JSON artifact once, allowing only an identical deterministic rerun."""
    path = Path(path)
    normalized = json.loads(json.dumps(payload, allow_nan=False))
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != normalized:
            raise FileExistsError(
                f"Refusing to overwrite an existing, different result: {path}"
            )
        return
    save_json(path, normalized)


def save_predictions(path: Path, predictions: dict[str, np.ndarray]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **predictions)


def explain_prediction(
    detection_probability: Sequence[float],
    detection_prediction: Sequence[int],
    concentration_log10_prediction: Sequence[float],
    detection_ids: Sequence[int],
    regression_ids: Sequence[int],
    component_names: dict[int, str],
) -> dict[str, Any]:
    probabilities = np.asarray(detection_probability, dtype=np.float64)
    detected = np.asarray(detection_prediction, dtype=bool)
    concentration = np.asarray(concentration_log10_prediction, dtype=np.float64)
    if probabilities.shape != (len(detection_ids),) or detected.shape != probabilities.shape:
        raise ValueError("Detection outputs must match detection_ids.")
    if concentration.shape != (len(regression_ids),):
        raise ValueError("Concentration outputs must match regression_ids.")
    regression_lookup = {int(gas_id): i for i, gas_id in enumerate(regression_ids)}
    gases: list[dict[str, Any]] = []
    for index in np.flatnonzero(detected):
        gas_id = int(detection_ids[index])
        record: dict[str, Any] = {
            "component_id": gas_id,
            "name": component_names.get(gas_id, f"component_{gas_id}"),
            "probability": float(probabilities[index]),
        }
        concentration_index = regression_lookup.get(gas_id)
        if concentration_index is not None and np.isfinite(concentration[concentration_index]):
            bounded_log_ppm = float(np.clip(concentration[concentration_index], -3.0, 5.0))
            record["estimated_ppm"] = float(10.0**bounded_log_ppm)
        gases.append(record)
    if gases:
        descriptions = []
        for gas in gases:
            phrase = f"{gas['name']} (presence probability {gas['probability']:.2f}"
            if "estimated_ppm" in gas:
                phrase += f", estimated {gas['estimated_ppm']:.4g} ppm"
            descriptions.append(phrase + ")")
        summary = "Predicted gas mixture: " + "; ".join(descriptions) + "."
    else:
        summary = "No supported gas class exceeded its validation-selected detection threshold."
    return {
        "summary": summary,
        "predicted_gases": gases,
        "limitations": [
            "Concentrations are model estimates, not calibrated safety measurements.",
            "No gas-specific safety warning is provided because no verified warning source is configured.",
        ],
    }


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        generator=generator,
        drop_last=False,
    )
