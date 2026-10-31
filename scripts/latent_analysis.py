"""Post-hoc latent-space analysis helpers for the pretrained M2 encoder."""
from __future__ import annotations

import json
import csv
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.pretrain_pipeline import ChannelStats, H5SplitDataset, normalize_batch


def sample_validation_groups(
    validation_group_ids: Sequence[int] | set[int],
    test_group_ids: Sequence[int] | set[int],
    sample_size: int = 5_000,
    seed: int = 2027,
) -> np.ndarray:
    """Choose a deterministic, unique validation-only sample of group IDs."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    validation = np.unique(np.asarray(list(validation_group_ids), dtype=np.int64))
    test = set(int(group_id) for group_id in test_group_ids)
    if validation.size == 0:
        raise ValueError("validation_group_ids must not be empty.")
    overlap = test.intersection(validation.tolist())
    if overlap:
        raise ValueError(f"Validation and test groups overlap: {min(overlap)}.")
    count = min(int(sample_size), validation.size)
    rng = np.random.default_rng(seed)
    selected = rng.choice(validation, size=count, replace=False)
    selected.sort()
    if np.unique(selected).size != selected.size:
        raise RuntimeError("Validation group sampling produced duplicate IDs.")
    return selected


def select_representative_rows(
    dataset: H5SplitDataset,
    selected_group_ids: Sequence[int],
    rows_per_group: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the earliest indexed row per group and its absolute row index.

    Dataset indexing is sorted by file and then by row, so the first row is a
    stable representative. Absolute row indices use cumulative file lengths.
    """
    selected = np.asarray(selected_group_ids, dtype=np.int64)
    if selected.size == 0 or np.unique(selected).size != selected.size:
        raise ValueError("selected_group_ids must be non-empty and unique.")
    if not set(selected.tolist()).issubset(dataset.selected_groups):
        raise ValueError("The dataset does not contain every selected group.")

    group_by_row = indexed_group_ids(dataset)
    counts = Counter(group_by_row.tolist())
    invalid = [int(group_id) for group_id in selected if counts[group_id] != rows_per_group]
    if invalid:
        raise ValueError(
            f"Expected {rows_per_group} indexed spectra per selected group; "
            f"invalid group {invalid[0]} has {counts[invalid[0]]}."
        )

    representative_indices = []
    for group_id in selected:
        rows = np.flatnonzero(group_by_row == group_id)
        representative_indices.append(int(rows[0]))

    file_lengths = []
    for path in dataset.files:
        with h5py.File(path, "r") as handle:
            file_lengths.append(len(handle["group_id"]))
    file_offsets = np.cumsum([0, *file_lengths[:-1]], dtype=np.int64)
    global_rows = np.asarray(
        [
            file_offsets[int(dataset.file_indices[index])]
            + int(dataset.row_indices[index])
            for index in representative_indices
        ],
        dtype=np.int64,
    )
    return np.asarray(representative_indices, dtype=np.int64), global_rows


def indexed_group_ids(dataset: H5SplitDataset) -> np.ndarray:
    """Return group IDs aligned to the dataset's deterministic row index."""
    group_by_row = np.empty(len(dataset), dtype=np.int64)
    for file_index in np.unique(dataset.file_indices):
        indices = np.flatnonzero(dataset.file_indices == file_index)
        with h5py.File(dataset.files[int(file_index)], "r") as handle:
            group_by_row[indices] = handle["group_id"][dataset.row_indices[indices]]
    return group_by_row


def read_group_component_ids(
    dataset: H5SplitDataset,
    selected_group_ids: Sequence[int],
    row_group_ids: np.ndarray,
    rows_per_group: int = 3,
) -> dict[int, tuple[int, ...]]:
    """Read component identities for selected groups and check sibling rows."""
    selected = set(int(group_id) for group_id in selected_group_ids)
    labels: dict[int, list[tuple[int, ...]]] = {group_id: [] for group_id in selected}
    for file_index in np.unique(dataset.file_indices):
        row_indices = np.flatnonzero(dataset.file_indices == file_index)
        selected_indices = [
            int(index) for index in row_indices if int(row_group_ids[index]) in selected
        ]
        if not selected_indices:
            continue
        with h5py.File(dataset.files[int(file_index)], "r") as handle:
            offsets = handle["component_offsets"][:]
            component_ids = handle["component_ids"]
            for index in selected_indices:
                row = int(dataset.row_indices[index])
                group_id = int(row_group_ids[index])
                start, end = int(offsets[row]), int(offsets[row + 1])
                labels[group_id].append(
                    tuple(sorted(set(int(value) for value in component_ids[start:end])))
                )

    result: dict[int, tuple[int, ...]] = {}
    for group_id in sorted(selected):
        sibling_labels = labels[group_id]
        if len(sibling_labels) != rows_per_group:
            raise ValueError(
                f"Group {group_id} has {len(sibling_labels)} label records; "
                f"expected {rows_per_group}."
            )
        if any(value != sibling_labels[0] for value in sibling_labels[1:]):
            raise ValueError(f"Component identities differ between spectra in group {group_id}.")
        result[group_id] = sibling_labels[0]
    return result


def component_presence_matrix(
    group_ids: Sequence[int],
    group_component_ids: Mapping[int, Sequence[int]],
    component_names: Mapping[int, str] | None = None,
) -> tuple[np.ndarray, list[int], list[str]]:
    """Build post-hoc presence labels from component IDs, including ODS labels."""
    ordered_groups = [int(group_id) for group_id in group_ids]
    if len(set(ordered_groups)) != len(ordered_groups):
        raise ValueError("group_ids must be unique.")
    component_ids = sorted(
        {
            int(component_id)
            for group_id in ordered_groups
            for component_id in group_component_ids[group_id]
        }
    )
    id_to_column = {component_id: column for column, component_id in enumerate(component_ids)}
    labels = np.zeros((len(ordered_groups), len(component_ids)), dtype=np.bool_)
    for row, group_id in enumerate(ordered_groups):
        for component_id in set(group_component_ids[group_id]):
            labels[row, id_to_column[int(component_id)]] = True
    names = [
        (component_names or {}).get(component_id, f"component_{component_id}")
        for component_id in component_ids
    ]
    return labels, component_ids, names


def neighborhood_label_jaccard(
    embeddings: np.ndarray,
    label_sets: Sequence[Sequence[int] | set[int]],
    k: int = 10,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Compare cosine-neighbor label overlap with a seeded random-pair baseline."""
    from sklearn.neighbors import NearestNeighbors

    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != len(label_sets):
        raise ValueError("embeddings must be a matrix aligned with label_sets.")
    if values.shape[0] <= k or k <= 0:
        raise ValueError("At least k + 1 samples and a positive k are required.")
    sets = [set(int(value) for value in labels) for labels in label_sets]
    nearest = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute")
    nearest.fit(values)
    candidates = nearest.kneighbors(return_distance=False)

    def jaccard(left: set[int], right: set[int]) -> float:
        union = left | right
        return 1.0 if not union else len(left & right) / len(union)

    neighbor_scores: list[float] = []
    for sample_index, candidate_indices in enumerate(candidates):
        neighbors = [int(index) for index in candidate_indices if int(index) != sample_index][:k]
        if len(neighbors) != k:
            raise RuntimeError(f"Could not identify {k} non-self neighbors for row {sample_index}.")
        neighbor_scores.extend(jaccard(sets[sample_index], sets[index]) for index in neighbors)

    sample_count = values.shape[0]
    pair_count = sample_count * k
    rng = np.random.default_rng(random_seed)
    left_indices = rng.integers(0, sample_count, size=pair_count)
    right_indices = rng.integers(0, sample_count - 1, size=pair_count)
    right_indices += right_indices >= left_indices
    random_scores = [
        jaccard(sets[int(left)], sets[int(right)])
        for left, right in zip(left_indices, right_indices)
    ]
    return {
        "sample_count": sample_count,
        "represented_component_count": len(set().union(*sets)),
        "k": k,
        "neighbor_label_jaccard_mean": float(np.mean(neighbor_scores)),
        "random_pair_label_jaccard_mean": float(np.mean(random_scores)),
        "random_pair_count": pair_count,
        "empty_empty_jaccard_convention": 1.0,
        "metric_note": (
            "Descriptive post-hoc label-set overlap, not classification accuracy; "
            "sensitive to class prevalence, group-label composition, and embedding distance."
        ),
    }


def load_embedding_artifact(
    path: Path,
    component_names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Load saved embeddings and ragged component IDs without reading source data."""
    required = {
        "embeddings",
        "group_ids",
        "representative_row_indices",
        "component_label_offsets",
        "component_label_ids",
    }
    with np.load(Path(path), allow_pickle=False) as artifact:
        missing = required.difference(artifact.files)
        if missing:
            raise ValueError(f"Embedding artifact is missing arrays: {sorted(missing)}.")
        embeddings = np.asarray(artifact["embeddings"])
        group_ids = np.asarray(artifact["group_ids"], dtype=np.int64)
        row_indices = np.asarray(artifact["representative_row_indices"], dtype=np.int64)
        offsets = np.asarray(artifact["component_label_offsets"], dtype=np.int64)
        label_ids = np.asarray(artifact["component_label_ids"], dtype=np.int64)

    sample_count = embeddings.shape[0] if embeddings.ndim == 2 else -1
    if (
        embeddings.ndim != 2
        or group_ids.shape != (sample_count,)
        or row_indices.shape != (sample_count,)
        or np.unique(group_ids).size != sample_count
    ):
        raise ValueError("Saved embeddings, group IDs, and row indices do not align.")
    if offsets.shape != (sample_count + 1,) or offsets[0] != 0:
        raise ValueError("Component label offsets must have one boundary per sample.")
    if offsets[-1] != label_ids.size or np.any(np.diff(offsets) < 0):
        raise ValueError("Component label offsets are invalid for the stored label IDs.")

    group_component_ids = {
        int(group_id): tuple(int(value) for value in label_ids[offsets[index] : offsets[index + 1]])
        for index, group_id in enumerate(group_ids)
    }
    presence, component_ids, names = component_presence_matrix(
        group_ids, group_component_ids, component_names
    )
    return {
        "embeddings": embeddings,
        "group_ids": group_ids,
        "representative_row_indices": row_indices,
        "group_component_ids": group_component_ids,
        "presence": presence,
        "component_ids": component_ids,
        "component_names": names,
    }


def _jaccard_score(left: set[int], right: set[int]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def _pair_category_counts(
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    labels: Sequence[set[int]],
) -> dict[str, Any]:
    left_indices = np.asarray(left_indices, dtype=np.int64)
    right_indices = np.asarray(right_indices, dtype=np.int64)
    if left_indices.ndim != 1 or right_indices.ndim != 1:
        raise ValueError("Pair endpoint indices must be one-dimensional.")
    if left_indices.shape != right_indices.shape:
        raise ValueError("Pair endpoint arrays must have matching shapes.")
    left_empty = np.fromiter(
        (not labels[int(index)] for index in left_indices), dtype=np.bool_, count=len(left_indices)
    )
    right_empty = np.fromiter(
        (not labels[int(index)] for index in right_indices), dtype=np.bool_, count=len(right_indices)
    )
    both_empty = left_empty & right_empty
    exactly_one_empty = left_empty ^ right_empty
    total = int(left_indices.size)
    both_count = int(np.count_nonzero(both_empty))
    one_count = int(np.count_nonzero(exactly_one_empty))
    return {
        "pair_count": total,
        "both_empty_count": both_count,
        "both_empty_percentage": 100.0 * both_count / total if total else 0.0,
        "exactly_one_empty_count": one_count,
        "exactly_one_empty_percentage": 100.0 * one_count / total if total else 0.0,
        "both_nonempty_count": total - both_count - one_count,
        "both_empty_mask": both_empty,
        "jaccard_scores": np.fromiter(
            (
                _jaccard_score(labels[int(left)], labels[int(right)])
                for left, right in zip(left_indices, right_indices)
            ),
            dtype=np.float64,
            count=total,
        ),
    }


def _pair_metric_summary(
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    labels: Sequence[set[int]],
) -> dict[str, Any]:
    counts = _pair_category_counts(left_indices, right_indices, labels)
    scores = counts.pop("jaccard_scores")
    both_empty = counts.pop("both_empty_mask")
    eligible_scores = scores[~both_empty]
    return {
        **counts,
        "mean_jaccard_including_both_empty": (
            float(np.mean(scores)) if scores.size else None
        ),
        "mean_jaccard_excluding_both_empty": (
            float(np.mean(eligible_scores)) if eligible_scores.size else None
        ),
        "pair_count_excluding_both_empty": int(eligible_scores.size),
    }


def _draw_cardinality_matched_pairs(
    query_cardinalities: np.ndarray,
    neighbor_cardinalities: np.ndarray,
    cardinalities: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw distinct random endpoints matching both original cardinalities."""
    if query_cardinalities.shape != neighbor_cardinalities.shape:
        raise ValueError("Query and neighbor cardinality arrays must have matching shapes.")
    buckets = {
        int(cardinality): np.flatnonzero(cardinalities == cardinality)
        for cardinality in np.unique(cardinalities)
    }
    matched_left: list[int] = []
    matched_right: list[int] = []
    unmatched = 0
    for query_cardinality, neighbor_cardinality in zip(
        query_cardinalities, neighbor_cardinalities
    ):
        query_bucket = buckets.get(int(query_cardinality), np.empty(0, dtype=np.int64))
        neighbor_bucket = buckets.get(int(neighbor_cardinality), np.empty(0, dtype=np.int64))
        if int(query_cardinality) == int(neighbor_cardinality):
            if query_bucket.size < 2:
                unmatched += 1
                continue
            left_position = int(rng.integers(query_bucket.size))
            right_position = int(rng.integers(query_bucket.size - 1))
            if right_position >= left_position:
                right_position += 1
            matched_left.append(int(query_bucket[left_position]))
            matched_right.append(int(query_bucket[right_position]))
        else:
            if query_bucket.size == 0 or neighbor_bucket.size == 0:
                unmatched += 1
                continue
            matched_left.append(int(rng.choice(query_bucket)))
            matched_right.append(int(rng.choice(neighbor_bucket)))
    return (
        np.asarray(matched_left, dtype=np.int64),
        np.asarray(matched_right, dtype=np.int64),
        unmatched,
    )


def neighborhood_sensitivity_audit(
    embeddings: np.ndarray,
    label_sets: Sequence[Sequence[int] | set[int]],
    k: int = 10,
    random_seed: int = 42,
    neighbor_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit empty-label effects and cardinality-matched random overlap."""
    values = _validate_reduction_input(embeddings)
    if values.shape[0] != len(label_sets):
        raise ValueError("embeddings must have one row per label set.")
    if k <= 0 or values.shape[0] <= k:
        raise ValueError("k must be positive and smaller than the sample count.")
    labels = [set(int(value) for value in sample_labels) for sample_labels in label_sets]
    cardinalities = np.asarray([len(sample_labels) for sample_labels in labels], dtype=np.int64)
    sample_count = len(labels)
    empty_sample_count = int(np.count_nonzero(cardinalities == 0))

    if neighbor_indices is None:
        neighbor_indices = cosine_neighbor_indices(values, k)
    else:
        neighbor_indices = np.asarray(neighbor_indices, dtype=np.int64)
        if neighbor_indices.shape != (sample_count, k + 1):
            raise ValueError(
                f"neighbor_indices must have shape {(sample_count, k + 1)}."
            )
        if not np.array_equal(neighbor_indices[:, 0], np.arange(sample_count)):
            raise ValueError("neighbor_indices column 0 must contain each query itself.")
        if np.any(neighbor_indices < 0) or np.any(neighbor_indices >= sample_count):
            raise ValueError("neighbor_indices contain an out-of-range sample index.")
    query_indices = np.repeat(np.arange(sample_count, dtype=np.int64), k)
    observed_neighbors = neighbor_indices[:, 1:].reshape(-1).astype(np.int64, copy=False)
    neighbor_metrics = _pair_metric_summary(query_indices, observed_neighbors, labels)

    pair_count = query_indices.size
    rng = np.random.default_rng(random_seed)
    random_left = rng.integers(0, sample_count, size=pair_count, dtype=np.int64)
    random_right = rng.integers(0, sample_count - 1, size=pair_count, dtype=np.int64)
    random_right += random_right >= random_left
    random_metrics = _pair_metric_summary(random_left, random_right, labels)

    matched_left, matched_right, unmatched_count = _draw_cardinality_matched_pairs(
        cardinalities[query_indices], cardinalities[observed_neighbors], cardinalities, rng
    )
    matched_metrics = _pair_metric_summary(matched_left, matched_right, labels)
    cardinality_pairs = Counter(
        (int(cardinalities[query]), int(cardinalities[neighbor]))
        for query, neighbor in zip(query_indices, observed_neighbors)
    )
    return {
        "sample_count": sample_count,
        "empty_label_sample_count": empty_sample_count,
        "empty_label_sample_percentage": 100.0 * empty_sample_count / sample_count,
        "represented_component_count": len(set().union(*labels)),
        "k": k,
        "random_seed": random_seed,
        "empty_empty_jaccard_convention": 1.0,
        "pair_exclusion_rule": (
            "Adjusted means exclude only pairs where both endpoint label sets are empty; "
            "exactly-one-empty pairs are retained with Jaccard zero."
        ),
        "nearest_neighbor_pairs": neighbor_metrics,
        "observed_endpoint_cardinalities": {
            "query": cardinalities[query_indices].tolist(),
            "neighbor": cardinalities[observed_neighbors].tolist(),
            "pair_order": "row-major by query sample, then nearest-neighbor rank",
        },
        "observed_endpoint_cardinality_pair_counts": [
            {
                "query_cardinality": query_cardinality,
                "neighbor_cardinality": neighbor_cardinality,
                "pair_count": count,
            }
            for (query_cardinality, neighbor_cardinality), count in sorted(
                cardinality_pairs.items()
            )
        ],
        "random_pairs": random_metrics,
        "cardinality_matched_random_pairs": {
            **matched_metrics,
            "attempted_pair_count": pair_count,
            "matched_pair_count": int(matched_left.size),
            "unmatched_pair_count": int(unmatched_count),
            "unmatched_pair_percentage": (
                100.0 * unmatched_count / pair_count if pair_count else 0.0
            ),
            "matching_rule": (
                "Each random endpoint has the same label cardinality as its corresponding "
                "observed query or neighbor, with distinct sample indices."
            ),
        },
        "metric_note": (
            "Descriptive post-hoc label-set overlap, not classification accuracy or proof "
            "of gas separability."
        ),
    }


def per_gas_neighborhood_analysis(
    neighbor_indices: np.ndarray,
    presence: np.ndarray,
    component_ids: Sequence[int],
    component_names: Sequence[str],
    minimum_support: int = 20,
) -> list[dict[str, Any]]:
    """Calculate post-hoc per-gas neighbor presence and prevalence enrichment."""
    neighbors = np.asarray(neighbor_indices, dtype=np.int64)
    labels = np.asarray(presence, dtype=np.bool_)
    component_ids = [int(value) for value in component_ids]
    component_names = [str(value) for value in component_names]
    if labels.ndim != 2 or neighbors.ndim != 2 or neighbors.shape[0] != labels.shape[0]:
        raise ValueError("neighbor_indices and presence must align by sample.")
    if labels.shape[1] != len(component_ids) or len(component_names) != len(component_ids):
        raise ValueError("Component IDs/names must match presence matrix columns.")
    if minimum_support <= 0:
        raise ValueError("minimum_support must be positive.")
    sample_count = labels.shape[0]
    if sample_count < 2 or neighbors.shape[1] < 2:
        raise ValueError("Neighbor indices must include self and at least one other sample.")
    if np.any(neighbors < 0) or np.any(neighbors >= sample_count):
        raise ValueError("neighbor_indices contain an out-of-range sample index.")
    if not np.array_equal(neighbors[:, 0], np.arange(sample_count)):
        raise ValueError("neighbor_indices column 0 must contain each query itself.")

    neighbor_only = neighbors[:, 1:]
    results: list[dict[str, Any]] = []
    for column, component_id in enumerate(component_ids):
        positive_query_indices = np.flatnonzero(labels[:, column])
        support = int(positive_query_indices.size)
        prevalence = support / sample_count
        if support:
            selected_neighbor_labels = labels[neighbor_only[positive_query_indices], column]
            positive_neighbor_count = int(np.count_nonzero(selected_neighbor_labels))
            comparison_count = int(selected_neighbor_labels.size)
            neighbor_rate: float | None = positive_neighbor_count / comparison_count
            random_expectation: float | None = (support - 1) / (sample_count - 1)
            enrichment: float | None = (
                neighbor_rate / random_expectation if random_expectation > 0 else None
            )
        else:
            positive_neighbor_count = 0
            comparison_count = 0
            neighbor_rate = None
            random_expectation = 0.0
            enrichment = None
        results.append(
            {
                "component_id": component_id,
                "component_name": component_names[column],
                "positive_sample_support": support,
                "minimum_support": minimum_support,
                "meets_minimum_support": support >= minimum_support,
                "global_prevalence": prevalence,
                "positive_query_neighbor_count": positive_neighbor_count,
                "positive_query_neighbor_comparisons": comparison_count,
                "neighbor_presence_rate": neighbor_rate,
                "random_pair_expected_neighbor_presence_rate": random_expectation,
                "enrichment_ratio_vs_random_pair_expectation": enrichment,
                "interpretation_note": (
                    "Descriptive post-hoc statistic; not classification accuracy or proof "
                    "of individual-gas separability."
                ),
            }
        )
    return results


def cosine_neighbor_indices(embeddings: np.ndarray, k: int = 10) -> np.ndarray:
    """Return each sample followed by its k exact cosine nearest neighbors."""
    values = _validate_reduction_input(embeddings)
    if k <= 0 or values.shape[0] <= k:
        raise ValueError("k must be positive and smaller than the sample count.")
    from sklearn.neighbors import NearestNeighbors

    search = NearestNeighbors(
        n_neighbors=k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=1,
    )
    search.fit(values)
    candidates = search.kneighbors(values, return_distance=False)
    neighbors = np.empty((values.shape[0], k + 1), dtype=np.int32)
    neighbors[:, 0] = np.arange(values.shape[0], dtype=np.int32)
    for row, candidate_indices in enumerate(candidates):
        non_self = candidate_indices[candidate_indices != row][:k]
        if non_self.size != k:
            raise RuntimeError(f"Could not identify {k} non-self neighbors for row {row}.")
        neighbors[row, 1:] = non_self.astype(np.int32, copy=False)
    return neighbors


def write_neighborhood_sensitivity_artifacts(
    output_dir: Path,
    sensitivity: Mapping[str, Any],
    per_gas_rows: Sequence[Mapping[str, Any]],
    manifest_path: Path,
    audit_settings: Mapping[str, Any],
) -> tuple[Path, Path, Path]:
    """Write sensitivity JSON/CSV and add audit provenance to the manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sensitivity_path = output_dir / "neighborhood_sensitivity.json"
    per_gas_path = output_dir / "per_gas_neighborhood_analysis.csv"
    write_json(sensitivity_path, sensitivity)

    if per_gas_rows:
        fieldnames = list(per_gas_rows[0].keys())
    else:
        fieldnames = [
            "component_id",
            "component_name",
            "positive_sample_support",
            "minimum_support",
            "meets_minimum_support",
            "global_prevalence",
            "positive_query_neighbor_count",
            "positive_query_neighbor_comparisons",
            "neighbor_presence_rate",
            "random_pair_expected_neighbor_presence_rate",
            "enrichment_ratio_vs_random_pair_expectation",
            "interpretation_note",
        ]
    with per_gas_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_gas_rows)

    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["neighborhood_sensitivity_audit"] = {
        **dict(audit_settings),
        "sensitivity_artifact": sensitivity_path.name,
        "per_gas_artifact": per_gas_path.name,
        "results_generated": True,
    }
    write_json(manifest_path, manifest)
    return sensitivity_path, per_gas_path, manifest_path


def _validate_reduction_input(embeddings: np.ndarray) -> np.ndarray:
    try:
        raw_values = np.asarray(embeddings)
    except (TypeError, ValueError) as error:
        raise ValueError("embeddings must be a rectangular numeric matrix.") from error
    if raw_values.ndim != 2:
        raise ValueError(
            f"embeddings must be a 2D matrix; received shape {raw_values.shape}."
        )
    if raw_values.shape[0] < 3:
        raise ValueError(
            f"At least three samples are required for UMAP and t-SNE; "
            f"received {raw_values.shape[0]}."
        )
    if raw_values.shape[1] < 2:
        raise ValueError(
            f"Embeddings need at least two features for 2D t-SNE; "
            f"received {raw_values.shape[1]}."
        )
    if not np.issubdtype(raw_values.dtype, np.number) or np.iscomplexobj(raw_values):
        raise ValueError(
            f"embeddings must contain real numeric values; received dtype {raw_values.dtype}."
        )
    try:
        values = np.ascontiguousarray(raw_values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("embeddings could not be represented as float32 values.") from error
    if not np.isfinite(values).all():
        raise ValueError("embeddings contain NaN or infinite values.")
    zero_norm_rows = np.flatnonzero(np.linalg.norm(values, axis=1) == 0)
    if zero_norm_rows.size:
        raise ValueError(
            "Cosine-distance UMAP cannot use zero-norm embeddings; "
            f"first affected row: {int(zero_norm_rows[0])}."
        )
    return values


def _exact_cosine_neighbors(
    values: np.ndarray, n_neighbors: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic exact cosine neighbors for UMAP's precomputed input."""
    from sklearn.neighbors import NearestNeighbors

    sample_count = values.shape[0]
    search = NearestNeighbors(
        n_neighbors=min(n_neighbors + 1, sample_count),
        metric="cosine",
        algorithm="brute",
        n_jobs=1,
    )
    search.fit(values)
    candidate_distances, candidate_indices = search.kneighbors(values, return_distance=True)
    indices = np.empty((sample_count, n_neighbors), dtype=np.int32)
    distances = np.empty((sample_count, n_neighbors), dtype=np.float32)
    indices[:, 0] = np.arange(sample_count, dtype=np.int32)
    distances[:, 0] = 0.0
    for row in range(sample_count):
        keep = candidate_indices[row] != row
        row_indices = candidate_indices[row, keep]
        row_distances = candidate_distances[row, keep]
        order = np.lexsort((row_indices, row_distances))
        chosen_indices = row_indices[order][: n_neighbors - 1]
        chosen_distances = row_distances[order][: n_neighbors - 1]
        if chosen_indices.size != n_neighbors - 1:
            raise RuntimeError(
                f"Exact cosine search returned too few neighbors for row {row}."
            )
        indices[row, 1:] = chosen_indices.astype(np.int32, copy=False)
        distances[row, 1:] = chosen_distances.astype(np.float32, copy=False)
    return indices, distances


def reduce_embeddings(
    embeddings: np.ndarray,
    seed: int = 42,
    umap_parameters: Mapping[str, Any] | None = None,
    tsne_parameters: Mapping[str, Any] | None = None,
    tsne_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute genuine UMAP and t-SNE coordinates without using labels.

    Exact cosine neighbors are supplied to UMAP to avoid the approximate
    PyNNDescent random-projection forest path that fails in some environments.
    """
    from sklearn.manifold import TSNE
    import inspect

    values = _validate_reduction_input(embeddings)
    umap_config = {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine"}
    umap_config.update(dict(umap_parameters or {}))
    umap_config["random_state"] = seed
    umap_neighbors = int(umap_config["n_neighbors"])
    if not 2 <= umap_neighbors < len(values):
        raise ValueError("UMAP n_neighbors must be between 2 and sample_count - 1.")
    if umap_config["metric"] != "cosine":
        raise ValueError(
            "Exact-neighbor UMAP currently supports only metric='cosine'; "
            f"received {umap_config['metric']!r}."
        )
    if umap_config.get("metric_kwds"):
        raise ValueError("UMAP metric_kwds are not supported by the exact cosine search.")
    try:
        import umap
    except ImportError as error:
        raise ImportError("UMAP requires the optional dependencies in requirements-m5.txt.") from error
    knn_indices, knn_distances = _exact_cosine_neighbors(values, umap_neighbors)
    umap_model = umap.UMAP(
        n_components=2,
        precomputed_knn=(knn_indices, knn_distances, None),
        **umap_config,
    )
    umap_coordinates = umap_model.fit_transform(values)

    tsne_config = {
        "n_components": 2,
        "perplexity": min(30.0, float(len(values) - 1) / 3.0),
        "init": "pca",
        "learning_rate": "auto",
        "random_state": seed if tsne_seed is None else tsne_seed,
    }
    tsne_config.update(dict(tsne_parameters or {}))
    tsne_config["random_state"] = seed if tsne_seed is None else tsne_seed
    if not 0 < float(tsne_config["perplexity"]) < len(values):
        raise ValueError("t-SNE perplexity must be positive and less than sample_count.")
    iteration_parameter = (
        "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
    )
    tsne_config[iteration_parameter] = int(tsne_config.pop("iterations", 1_000))
    tsne_coordinates = TSNE(**tsne_config).fit_transform(values)
    umap_coordinates = np.asarray(umap_coordinates, dtype=np.float32)
    tsne_coordinates = np.asarray(tsne_coordinates, dtype=np.float32)
    expected_shape = (values.shape[0], 2)
    if umap_coordinates.shape != expected_shape:
        raise RuntimeError(
            f"UMAP returned shape {umap_coordinates.shape}; expected {expected_shape}."
        )
    if tsne_coordinates.shape != expected_shape:
        raise RuntimeError(
            f"t-SNE returned shape {tsne_coordinates.shape}; expected {expected_shape}."
        )
    if not np.isfinite(umap_coordinates).all():
        raise RuntimeError("UMAP returned NaN or infinite coordinates.")
    if not np.isfinite(tsne_coordinates).all():
        raise RuntimeError("t-SNE returned NaN or infinite coordinates.")
    return umap_coordinates, tsne_coordinates


def extract_encoder_embeddings(
    encoder: torch.nn.Module,
    dataset: H5SplitDataset,
    representative_indices: Sequence[int],
    expected_group_ids: Sequence[int],
    stats: ChannelStats,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract pooled, unmasked encoder features; labels are never passed in."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for embedding extraction but is unavailable.")
    selected_rows = [int(index) for index in representative_indices]
    expected_groups = np.asarray(expected_group_ids, dtype=np.int64)
    loader = DataLoader(
        Subset(dataset, selected_rows),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    encoder.to(device)
    encoder.eval()
    feature_batches = []
    extracted_groups = []
    with torch.inference_mode():
        for batch in loader:
            valid_mask = batch["valid_mask"].to(device)
            normalized = normalize_batch(batch["spectrum"], valid_mask, stats, device)
            tokens = encoder(normalized, valid_mask)
            pooled = encoder.pool(tokens, valid_mask)
            feature_batches.append(pooled.cpu().numpy().astype(np.float32, copy=False))
            extracted_groups.extend(batch["group_id"].cpu().numpy().tolist())
    if not np.array_equal(np.asarray(extracted_groups, dtype=np.int64), expected_groups):
        raise RuntimeError("Extracted representative group order does not match the sample.")
    if not feature_batches:
        raise ValueError("No representative spectra were extracted.")
    return np.concatenate(feature_batches, axis=0)


def create_interactive_figure(
    coordinates: np.ndarray,
    group_ids: Sequence[int],
    representative_row_indices: Sequence[int],
    labels: np.ndarray,
    component_ids: Sequence[int],
    component_names: Sequence[str],
    title: str,
    max_gas_options: int = 15,
) -> Any:
    """Create one interactive scatter with component-count and presence coloring."""
    import plotly.graph_objects as go

    coords = np.asarray(coordinates)
    presence = np.asarray(labels, dtype=np.bool_)
    if (
        coords.shape != (len(group_ids), 2)
        or presence.shape != (len(group_ids), len(component_ids))
        or len(representative_row_indices) != len(group_ids)
        or len(component_names) != len(component_ids)
    ):
        raise ValueError("Coordinates, labels, and metadata must align with group_ids.")
    counts = presence.sum(axis=1).astype(int)
    hover = []
    for row, group_id in enumerate(group_ids):
        gases = [component_names[index] for index in np.flatnonzero(presence[row])]
        hover.append(
            f"Group ID: {int(group_id)}<br>"
            f"Representative row: {int(representative_row_indices[row])}<br>"
            f"Gas names: {', '.join(gases) if gases else 'No labeled components'}"
        )
    figure = go.Figure(
        go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers",
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            marker={
                "color": counts,
                "colorscale": "Viridis",
                "cmin": 0,
                "cmax": max(1, int(counts.max(initial=0))),
                "colorbar": {"title": "Gas component count"},
                "size": 7,
                "opacity": 0.8,
            },
        )
    )
    color_options = [
        {
            "label": "Number of gas components",
            "values": counts.tolist(),
            "title": "Gas component count",
            "colorscale": "Viridis",
            "cmin": 0,
            "cmax": max(1, int(counts.max(initial=0))),
            "tickvals": None,
            "ticktext": None,
        }
    ]
    frequencies = presence.sum(axis=0)
    if max_gas_options < 0:
        raise ValueError("max_gas_options cannot be negative.")
    top_indices = sorted(
        range(len(component_ids)),
        key=lambda index: (-int(frequencies[index]), int(component_ids[index])),
    )[:max_gas_options]
    for index in top_indices:
        color_options.append(
            {
                "label": f"{component_names[index]} present/absent",
                "values": presence[:, index].astype(int).tolist(),
                "title": f"{component_names[index]} presence/absence",
                "colorscale": ["#355070", "#e56b6f"],
                "cmin": 0,
                "cmax": 1,
                "tickvals": [0, 1],
                "ticktext": ["Absent", "Present"],
            }
        )
    buttons = [
        {
            "label": option["label"],
            "method": "restyle",
            "args": [
                {
                    "marker.color": [option["values"]],
                    "marker.colorscale": [option["colorscale"]],
                    "marker.cmin": [option["cmin"]],
                    "marker.cmax": [option["cmax"]],
                    "marker.colorbar.title": [option["title"]],
                    "marker.colorbar.tickvals": [option["tickvals"]],
                    "marker.colorbar.ticktext": [option["ticktext"]],
                }
            ],
        }
        for option in color_options
    ]
    figure.update_layout(
        title=title,
        xaxis_title="Dimension 1",
        yaxis_title="Dimension 2",
        template="plotly_white",
        annotations=[
            {
                "text": "Color by",
                "showarrow": False,
                "x": 1.02,
                "y": 1.08,
                "xref": "paper",
                "yref": "paper",
            }
        ],
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 1.02,
                "xanchor": "left",
                "y": 1,
                "yanchor": "top",
            }
        ],
        margin={"r": 220, "t": 90},
    )
    return figure


def write_embeddings_npz(
    path: Path,
    embeddings: np.ndarray,
    group_ids: Sequence[int],
    representative_row_indices: Sequence[int],
    group_component_ids: Mapping[int, Sequence[int]],
) -> None:
    """Save compact float embeddings and ragged component IDs as flat offsets."""
    ordered_groups = np.asarray(group_ids, dtype=np.int64)
    vectors = np.asarray(embeddings, dtype=np.float32)
    representative_rows = np.asarray(representative_row_indices, dtype=np.int64)
    if (
        vectors.ndim != 2
        or vectors.shape[0] != ordered_groups.size
        or representative_rows.size != ordered_groups.size
        or np.unique(ordered_groups).size != ordered_groups.size
    ):
        raise ValueError(
            "Embeddings, unique group IDs, and representative row indices must align."
        )
    offsets = [0]
    labels: list[int] = []
    for group_id in ordered_groups:
        labels.extend(sorted(set(int(value) for value in group_component_ids[int(group_id)])))
        offsets.append(len(labels))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        embeddings=vectors,
        group_ids=ordered_groups,
        representative_row_indices=representative_rows,
        component_label_offsets=np.asarray(offsets, dtype=np.int64),
        component_label_ids=np.asarray(labels, dtype=np.int32),
    )


def build_analysis_summary(
    group_ids: Sequence[int],
    group_component_ids: Mapping[int, Sequence[int]],
    component_names: Mapping[int, str],
    neighborhood_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine post-hoc label frequencies and neighborhood diagnostics."""
    frequencies = Counter(
        int(component_id)
        for group_id in group_ids
        for component_id in set(group_component_ids[int(group_id)])
    )
    return {
        "selected_group_count": len(group_ids),
        "represented_component_count": len(frequencies),
        "component_frequencies": [
            {
                "component_id": component_id,
                "name": component_names.get(component_id, f"component_{component_id}"),
                "group_count": count,
                "group_fraction": count / len(group_ids),
            }
            for component_id, count in sorted(
                frequencies.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        "neighborhood_consistency": dict(neighborhood_metrics),
        "interpretation_note": (
            "Labels are used only for post-hoc interpretation. Neighborhood overlap is "
            "descriptive and is not classification accuracy or evidence of causality."
        ),
    }


def write_json(path: Path, content: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")
