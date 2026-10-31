"""Make one opt-in Groq request using an existing saved prediction shard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from scripts.downstream_pipeline import explain_prediction, read_component_names
from scripts.groq_interpretation import (
    build_prediction_payload,
    interpret_prediction_with_groq,
)


DEFAULT_RUN_DIR = Path(
    "outputs/m3/downstream_10pct_full_pretrain/"
    "monitor_val10pct_seed2028_5epochs/pretrained_frozen"
)


def find_first_predicted_row(
    prediction_dir: Path,
) -> Optional[Tuple[Path, int, int, int]]:
    """Return shard path, shard row, global row, and group ID for first prediction."""
    manifest_path = prediction_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prediction shard manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest.get("shards")
    if not isinstance(shards, list):
        raise ValueError(f"Invalid prediction shard manifest: {manifest_path}")

    global_offset = 0
    for shard_name in shards:
        if not isinstance(shard_name, str):
            raise ValueError(f"Invalid shard entry in prediction manifest: {shard_name!r}")
        shard_path = prediction_dir.parent / Path(shard_name.replace("\\", "/"))
        if not shard_path.is_file():
            raise FileNotFoundError(f"Prediction shard listed in manifest is missing: {shard_path}")
        with np.load(shard_path) as predictions:
            thresholded = predictions["detection_prediction"]
            group_ids = predictions["group_id"]
            if thresholded.ndim != 2 or group_ids.ndim != 1:
                raise ValueError(f"Invalid prediction array shapes in {shard_path}")
            if thresholded.shape[0] != group_ids.shape[0]:
                raise ValueError(f"Prediction/group row count mismatch in {shard_path}")
            predicted_rows = np.flatnonzero(np.any(thresholded != 0, axis=1))
            if predicted_rows.size:
                row = int(predicted_rows[0])
                return shard_path, row, global_offset + row, int(group_ids[row])
            global_offset += len(group_ids)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Interpret one existing saved gas prediction using Groq."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    row_selection = parser.add_mutually_exclusive_group()
    row_selection.add_argument("--row-index", type=int)
    row_selection.add_argument(
        "--find-predicted-row",
        action="store_true",
        help="Use the first saved spectrum with at least one thresholded predicted gas.",
    )
    parser.add_argument(
        "--components",
        type=Path,
        default=Path("Internship_Spectra_3M/components.json"),
    )
    args = parser.parse_args()

    threshold_path = args.run_dir / "validation_thresholds.json"
    metrics_path = args.run_dir / "test_metrics.json"
    prediction_dir = args.run_dir / "test_predictions"
    for path in (threshold_path, metrics_path, args.components):
        if not path.is_file():
            raise FileNotFoundError(f"Required saved prediction artifact not found: {path}")

    threshold_data = json.loads(threshold_path.read_text(encoding="utf-8"))
    if threshold_data.get("selected_using") != "validation only":
        raise ValueError("The saved thresholds are not marked as validation-selected.")
    threshold_records = threshold_data["thresholds"]
    detection_ids = [int(record["component_id"]) for record in threshold_records]
    thresholds = [float(record["threshold"]) for record in threshold_records]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    regression_ids = [
        int(record["component_id"])
        for record in metrics["concentration"]["per_gas"]
    ]
    component_names = read_component_names(args.components)

    if args.find_predicted_row:
        selected_row = find_first_predicted_row(prediction_dir)
        if selected_row is None:
            print("No saved spectrum has any thresholded predicted gas.")
            return 0
        shard_path, row, row_index, group_id = selected_row
    else:
        row_index = 0 if args.row_index is None else args.row_index
        shard_path = prediction_dir / "part_00000.npz"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Required saved prediction artifact not found: {shard_path}")
        group_id = -1
        row = row_index

    with np.load(shard_path) as predictions:
        if row < 0 or row >= len(predictions["group_id"]):
            raise IndexError(
                f"row-index {row_index} is outside the selected shard "
                f"(0..{len(predictions['group_id']) - 1})."
            )
        deterministic = explain_prediction(
            predictions["detection_probability"][row],
            predictions["detection_prediction"][row],
            predictions["concentration_log10_prediction"][row],
            detection_ids,
            regression_ids,
            component_names,
        )
        group_id = int(predictions["group_id"][row])

    payload = build_prediction_payload(deterministic, thresholds, detection_ids)
    result = interpret_prediction_with_groq(payload, deterministic)
    print(f"Selected row index: {row_index}")
    print(f"Group ID: {group_id}")
    gas_names = [gas["name"] for gas in deterministic["predicted_gases"]]
    print("Predicted gas names: " + (", ".join(gas_names) if gas_names else "(none)"))
    print("Groq interpretation response:")
    print(json.dumps(result, indent=2))
    if "client_base_url" in result:
        print(f"Effective Groq client base URL: {result['client_base_url']}")
    if result["source"] != "groq":
        print(
            "\nGroq was not used; the safe deterministic explanation was returned "
            f"(reason: {result['fallback_reason']})."
        )
        if "provider_error_type" in result:
            print(f"Provider error type: {result['provider_error_type']}")
            print(f"Provider error message: {result['provider_error_message']}")
        if "response_error_type" in result:
            print(f"Response error type: {result['response_error_type']}")
            print(f"Response error message: {result['response_error_message']}")
        if "response_finish_reason" in result:
            print(f"Response finish reason: {result['response_finish_reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
