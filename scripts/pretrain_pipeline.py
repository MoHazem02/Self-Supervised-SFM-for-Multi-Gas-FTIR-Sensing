"""Streaming HDF5 utilities and resumable training for M2 MAE pretraining."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


@dataclass
class ChannelStats:
    """Per-channel training-set normalization statistics."""

    mean: np.ndarray
    std: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> "ChannelStats":
        with np.load(path) as data:
            return cls(mean=data["mean"], std=data["std"])


class H5SplitDataset(Dataset):
    """Index selected group rows across HDF5 files with process-local handles."""

    def __init__(
        self,
        files: Sequence[Path],
        group_ids: set[int],
        max_groups: int | None = None,
        seed: int = 42,
    ) -> None:
        self.files = tuple(Path(path) for path in sorted(files))
        if not self.files:
            raise FileNotFoundError("No spectra HDF5 files were found.")
        if not group_ids:
            raise ValueError("group_ids must contain at least one group.")

        selected = np.asarray(sorted(group_ids), dtype=np.int64)
        if max_groups is not None and len(selected) > max_groups:
            if max_groups <= 0:
                raise ValueError("max_groups must be positive or None.")
            rng = np.random.default_rng(seed)
            selected = np.sort(rng.choice(selected, size=max_groups, replace=False))
        self.selected_groups = set(selected.tolist())
        self._group_lookup = np.zeros(int(selected.max()) + 1, dtype=np.bool_)
        self._group_lookup[selected] = True

        file_indices: list[np.ndarray] = []
        row_indices: list[np.ndarray] = []
        for file_index, path in enumerate(self.files):
            with h5py.File(path, "r") as handle:
                group_ids_in_file = handle["group_id"][:]
            in_range = group_ids_in_file < len(self._group_lookup)
            selected_rows = np.flatnonzero(
                in_range & self._group_lookup[np.minimum(group_ids_in_file, len(self._group_lookup) - 1)]
            )
            if selected_rows.size:
                file_indices.append(np.full(selected_rows.size, file_index, dtype=np.uint16))
                row_indices.append(selected_rows.astype(np.uint32, copy=False))

        if not row_indices:
            raise ValueError("No rows matched the selected group IDs.")
        self.file_indices = np.concatenate(file_indices)
        self.row_indices = np.concatenate(row_indices)
        self._handles: dict[int, h5py.File] = {}

    def __len__(self) -> int:
        return int(self.row_indices.size)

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
        return {
            "spectrum": torch.from_numpy(spectrum),
            "valid_mask": torch.from_numpy(valid_mask),
            "group_id": torch.tensor(int(handle["group_id"][row_index]), dtype=torch.long),
        }

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


class BlockShuffleSampler(Sampler[int]):
    """Shuffle nearby row blocks to preserve HDF5 read locality."""

    def __init__(self, dataset: H5SplitDataset, block_size: int = 2048, seed: int = 42):
        if block_size <= 0:
            raise ValueError("block_size must be positive.")
        self.dataset = dataset
        self.block_size = block_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        blocks = [
            np.arange(start, min(start + self.block_size, len(self.dataset)))
            for start in range(0, len(self.dataset), self.block_size)
        ]
        rng.shuffle(blocks)
        for block in blocks:
            rng.shuffle(block)
            yield from block.tolist()


def discover_h5_files(data_dir: Path) -> list[Path]:
    files = sorted(Path(data_dir).glob("spectra_*.h5"))
    if not files:
        raise FileNotFoundError(f"No spectra_*.h5 files found in {data_dir}.")
    return files


def build_split_datasets(
    data_dir: Path,
    train_groups: set[int],
    val_groups: set[int],
    max_train_groups: int | None = None,
    max_val_groups: int | None = None,
    seed: int = 42,
    val_seed: int | None = None,
) -> tuple[H5SplitDataset, H5SplitDataset]:
    if train_groups & val_groups:
        raise ValueError("Training and validation group sets must be disjoint.")
    files = discover_h5_files(data_dir)
    train = H5SplitDataset(files, train_groups, max_train_groups, seed)
    validation = H5SplitDataset(
        files,
        val_groups,
        max_val_groups,
        seed + 1 if val_seed is None else val_seed,
    )
    if train.selected_groups & validation.selected_groups:
        raise RuntimeError("Training and validation groups overlap.")
    return train, validation


def fit_training_stats(
    files: Sequence[Path],
    train_groups: set[int],
    chunk_rows: int = 8192,
    std_floor: float = 1e-4,
) -> ChannelStats:
    """Fit channel-wise statistics from valid training entries only."""
    if not train_groups:
        raise ValueError("Cannot fit normalization without training groups.")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive.")

    selected = np.asarray(sorted(train_groups), dtype=np.int64)
    group_lookup = np.zeros(int(selected.max()) + 1, dtype=np.bool_)
    group_lookup[selected] = True
    sums = np.zeros(257, dtype=np.float64)
    sums_squared = np.zeros(257, dtype=np.float64)
    counts = np.zeros(257, dtype=np.int64)

    for path in files:
        with h5py.File(path, "r") as handle:
            groups = handle["group_id"]
            spectra = handle["spectra"]
            masks = handle["valid_mask"]
            for start in range(0, len(groups), chunk_rows):
                end = min(start + chunk_rows, len(groups))
                group_chunk = groups[start:end]
                in_range = group_chunk < len(group_lookup)
                keep = in_range & group_lookup[
                    np.minimum(group_chunk, len(group_lookup) - 1)
                ]
                if not np.any(keep):
                    continue
                selected_rows = start + np.flatnonzero(keep)
                values = np.asarray(spectra[selected_rows], dtype=np.float64)
                valid = np.asarray(masks[selected_rows], dtype=np.bool_)
                sums += np.where(valid, values, 0.0).sum(axis=0)
                sums_squared += np.where(valid, values * values, 0.0).sum(axis=0)
                counts += valid.sum(axis=0)

    if not np.any(counts):
        raise ValueError("No valid training spectrum values found for normalization.")
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    variance = np.divide(sums_squared, counts, out=np.zeros_like(sums_squared), where=counts > 0)
    variance = np.maximum(variance - mean * mean, 0.0)
    std = np.sqrt(variance)
    insufficient = counts == 0
    if np.any(insufficient):
        populated = ~insufficient
        mean[insufficient] = mean[populated].mean()
        std[insufficient] = std[populated].mean()
    std = np.maximum(std, std_floor)
    return ChannelStats(mean.astype(np.float32), std.astype(np.float32))


def fit_dataset_stats(
    dataset: H5SplitDataset,
    chunk_rows: int = 8192,
    std_floor: float = 1e-4,
) -> ChannelStats:
    """Fit statistics by reading only rows indexed in the selected training dataset."""
    if len(dataset) == 0:
        raise ValueError("Cannot fit normalization on an empty training dataset.")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive.")

    sums = np.zeros(257, dtype=np.float64)
    sums_squared = np.zeros(257, dtype=np.float64)
    counts = np.zeros(257, dtype=np.int64)
    for file_index, path in enumerate(dataset.files):
        dataset_positions = np.flatnonzero(dataset.file_indices == file_index)
        if not dataset_positions.size:
            continue
        row_indices = dataset.row_indices[dataset_positions]
        with h5py.File(path, "r") as handle:
            spectra = handle["spectra"]
            masks = handle["valid_mask"]
            for start in range(0, len(row_indices), chunk_rows):
                selected_rows = row_indices[start : start + chunk_rows].astype(np.int64)
                values = np.asarray(spectra[selected_rows], dtype=np.float64)
                valid = np.asarray(masks[selected_rows], dtype=np.bool_)
                sums += np.where(valid, values, 0.0).sum(axis=0)
                sums_squared += np.where(valid, values * values, 0.0).sum(axis=0)
                counts += valid.sum(axis=0)

    if not np.any(counts):
        raise ValueError("No valid training spectrum values found for normalization.")
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    variance = np.divide(sums_squared, counts, out=np.zeros_like(sums_squared), where=counts > 0)
    variance = np.maximum(variance - mean * mean, 0.0)
    std = np.sqrt(variance)
    insufficient = counts == 0
    if np.any(insufficient):
        populated = ~insufficient
        mean[insufficient] = mean[populated].mean()
        std[insufficient] = std[populated].mean()
    std = np.maximum(std, std_floor)
    return ChannelStats(mean.astype(np.float32), std.astype(np.float32))


def normalize_batch(
    spectrum: torch.Tensor,
    valid_mask: torch.Tensor,
    stats: ChannelStats,
    device: torch.device,
) -> torch.Tensor:
    mean = torch.as_tensor(stats.mean, dtype=spectrum.dtype, device=device)
    std = torch.as_tensor(stats.std, dtype=spectrum.dtype, device=device)
    normalized = (spectrum.to(device) - mean) / std
    return normalized.masked_fill(~valid_mask.to(device), 0.0)


def make_loader(
    dataset: H5SplitDataset,
    batch_size: int,
    training: bool,
    num_workers: int = 0,
    seed: int = 42,
) -> DataLoader:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    sampler = BlockShuffleSampler(dataset, seed=seed) if training else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        drop_last=training,
    )


def evaluate_masked_baselines(
    model: torch.nn.Module,
    val_loader: DataLoader,
    stats: ChannelStats,
    device: torch.device,
    max_batches: int = 8,
    seed: int = 1729,
) -> dict[str, float]:
    """Score MAE and simple baselines against identical masked valid channels."""
    if max_batches <= 0:
        raise ValueError("max_batches must be positive.")
    from itertools import islice

    model.eval()
    torch.manual_seed(seed)
    error_sums = {
        "MAE": 0.0,
        "Same-sample mean": 0.0,
        "Training-set mean": 0.0,
        "Linear interpolation": 0.0,
    }
    count = 0
    mean = torch.as_tensor(stats.mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(stats.std, dtype=torch.float32, device=device)
    with torch.no_grad():
        for batch in islice(val_loader, max_batches):
            valid = batch["valid_mask"].to(device, non_blocking=True)
            raw = batch["spectrum"].to(device, non_blocking=True)
            normalized = normalize_batch(raw, valid, stats, device)
            output = model(normalized, valid)
            masked = output["mask"] & valid
            prediction = output["pred"].float() * std + mean
            error_sums["MAE"] += float(((prediction - raw)[masked].square()).sum())
            raw_np = raw.cpu().numpy()
            valid_np = valid.cpu().numpy()
            masked_np = masked.cpu().numpy()
            training_mean = stats.mean
            for row in range(raw_np.shape[0]):
                target_positions = np.flatnonzero(masked_np[row])
                visible_positions = np.flatnonzero(valid_np[row] & ~masked_np[row])
                if target_positions.size == 0:
                    continue
                targets = raw_np[row, target_positions]
                same_sample_mean = (
                    raw_np[row, visible_positions].mean()
                    if visible_positions.size
                    else 0.0
                )
                error_sums["Same-sample mean"] += float(
                    np.square(same_sample_mean - targets).sum()
                )
                error_sums["Training-set mean"] += float(
                    np.square(training_mean[target_positions] - targets).sum()
                )
                if visible_positions.size == 0:
                    interpolated = np.zeros(target_positions.size, dtype=np.float32)
                elif visible_positions.size == 1:
                    interpolated = np.full(
                        target_positions.size,
                        raw_np[row, visible_positions[0]],
                        dtype=np.float32,
                    )
                else:
                    interpolated = np.interp(
                        target_positions,
                        visible_positions,
                        raw_np[row, visible_positions],
                    )
                error_sums["Linear interpolation"] += float(
                    np.square(interpolated - targets).sum()
                )
                count += int(target_positions.size)
    if count == 0:
        raise RuntimeError("Baseline evaluation found no masked valid channels.")
    return {name: value / count for name, value in error_sums.items()}


def _atomic_torch_save(state: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(state, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def train_mae(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    stats: ChannelStats,
    config: dict[str, Any],
    checkpoint_dir: Path,
    device: torch.device,
    resume_from: Path | None = None,
) -> dict[str, list[float]]:
    """Train and validate on CUDA, persisting resumable epoch checkpoints."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MAE pretraining requires an available CUDA device.")
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.05)),
        betas=tuple(config.get("betas", (0.9, 0.95))),
    )
    amp_enabled = bool(config.get("mixed_precision", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_raw_mse": [],
        "val_cosine": [],
    }
    start_epoch = 0
    best_val_loss = float("inf")
    stale_epochs = 0

    if resume_from is not None:
        checkpoint = torch.load(resume_from, map_location=device, weights_only=False)
        saved_strategy = checkpoint.get("config", {}).get("masking_strategy")
        requested_strategy = config.get("masking_strategy")
        if (
            saved_strategy is not None
            and requested_strategy is not None
            and saved_strategy != requested_strategy
        ):
            raise ValueError(
                f"Checkpoint masking strategy is {saved_strategy!r}, but the "
                f"requested strategy is {requested_strategy!r}."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["completed_epoch"])
        best_val_loss = float(checkpoint["best_val_loss"])
        stale_epochs = int(checkpoint.get("stale_epochs", 0))
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    epochs = int(config["epochs"])
    patience = int(config.get("early_stopping_patience", epochs))
    for epoch in range(start_epoch, epochs):
        if train_loader.sampler is not None and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        train_loss_sum = 0.0
        train_masked_count = 0
        for batch in train_loader:
            valid = batch["valid_mask"].to(device, non_blocking=True)
            spectrum = normalize_batch(batch["spectrum"], valid, stats, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                output = model(spectrum, valid)
                loss = output["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}.")
            scaler.scale(loss).backward()
            if config.get("grad_clip_norm") is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config["grad_clip_norm"])
                )
            scaler.step(optimizer)
            scaler.update()
            masked_count = int((output["mask"] & valid).sum().item())
            train_loss_sum += float(loss.detach()) * masked_count
            train_masked_count += masked_count
        train_loss = train_loss_sum / max(train_masked_count, 1)

        model.eval()
        torch.manual_seed(int(config.get("validation_seed", 1729)))
        val_loss_sum = 0.0
        val_raw_squared_error = 0.0
        val_cosine_sum = 0.0
        val_masked_count = 0
        mean = torch.as_tensor(stats.mean, dtype=torch.float32, device=device)
        std = torch.as_tensor(stats.std, dtype=torch.float32, device=device)
        with torch.no_grad():
            for batch in val_loader:
                valid = batch["valid_mask"].to(device, non_blocking=True)
                raw_target = batch["spectrum"].to(device, non_blocking=True)
                normalized = normalize_batch(raw_target, valid, stats, device)
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    output = model(normalized, valid)
                scored = output["mask"] & valid
                count = int(scored.sum().item())
                if count == 0:
                    continue
                raw_prediction = output["pred"].float() * std + mean
                val_loss_sum += float(output["loss"]) * count
                val_raw_squared_error += float(
                    ((raw_prediction - raw_target)[scored].square()).sum()
                )
                val_cosine_sum += float(output["cosine_sim"]) * count
                val_masked_count += count
        if val_masked_count == 0:
            raise RuntimeError("Validation produced no masked valid channels.")
        val_loss = val_loss_sum / val_masked_count
        val_raw_mse = val_raw_squared_error / val_masked_count
        val_cosine = val_cosine_sum / val_masked_count
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_raw_mse"].append(val_raw_mse)
        history["val_cosine"].append(val_cosine)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        state = {
            "completed_epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
            "stale_epochs": stale_epochs,
            "config": config,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        }
        _atomic_torch_save(state, checkpoint_dir / "latest.pt")
        _atomic_torch_save(state, checkpoint_dir / "last.pt")
        if improved:
            _atomic_torch_save(state, checkpoint_dir / "best.pt")
        (checkpoint_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(
            f"Epoch {epoch + 1}/{epochs}: train={train_loss:.6f}, "
            f"val={val_loss:.6f}, raw-val-MSE={val_raw_mse:.6f}"
        )
        if stale_epochs >= patience:
            print(f"Early stopping after {epoch + 1} epochs without improvement.")
            break
    return history
