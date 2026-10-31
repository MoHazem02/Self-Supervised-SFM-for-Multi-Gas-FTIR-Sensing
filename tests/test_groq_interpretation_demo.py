import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import groq_interpretation_demo


class TestGroqInterpretationDemo(unittest.TestCase):
    def write_shard(self, path, group_ids, detection_predictions):
        path.parent.mkdir(parents=True, exist_ok=True)
        row_count = len(group_ids)
        np.savez_compressed(
            path,
            group_id=np.asarray(group_ids, dtype=np.int64),
            detection_prediction=np.asarray(detection_predictions, dtype=np.uint8),
            detection_probability=np.full((row_count, 1), 0.8, dtype=np.float32),
            concentration_log10_prediction=np.full((row_count, 1), 2.0, dtype=np.float32),
        )

    def setup_run(self, root, shards):
        run_dir = root / "run"
        prediction_dir = run_dir / "test_predictions"
        prediction_dir.mkdir(parents=True)
        (run_dir / "validation_thresholds.json").write_text(
            json.dumps(
                {
                    "selected_using": "validation only",
                    "thresholds": [
                        {"component_id": 7, "threshold": 0.5},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "test_metrics.json").write_text(
            json.dumps(
                {
                    "concentration": {
                        "per_gas": [{"component_id": 7}],
                    }
                }
            ),
            encoding="utf-8",
        )
        component_path = root / "components.json"
        component_path.write_text(
            json.dumps([{"component_id": 7, "name": "CarbonDioxide_CO2"}]),
            encoding="utf-8",
        )
        shard_names = []
        for shard_name, group_ids, predictions in shards:
            shard_path = prediction_dir / shard_name
            self.write_shard(shard_path, group_ids, predictions)
            shard_names.append(str(Path("test_predictions") / shard_name))
        (prediction_dir / "manifest.json").write_text(
            json.dumps({"shards": shard_names}),
            encoding="utf-8",
        )
        return run_dir, component_path, prediction_dir

    def test_find_first_predicted_row_searches_shards_in_manifest_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _, _, prediction_dir = self.setup_run(
                Path(temp_dir),
                [
                    ("part_00000.npz", [12, 13], [[0], [0]]),
                    ("part_00001.npz", [14, 15], [[1], [1]]),
                ],
            )
            result = groq_interpretation_demo.find_first_predicted_row(prediction_dir)
        self.assertIsNotNone(result)
        shard_path, local_row, global_row, group_id = result
        self.assertEqual(shard_path.name, "part_00001.npz")
        self.assertEqual(local_row, 0)
        self.assertEqual(global_row, 2)
        self.assertEqual(group_id, 14)

    def test_find_first_predicted_row_returns_none_when_no_predictions_exist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _, _, prediction_dir = self.setup_run(
                Path(temp_dir),
                [("part_00000.npz", [20, 21], [[0], [0]])],
            )
            result = groq_interpretation_demo.find_first_predicted_row(prediction_dir)
        self.assertIsNone(result)

    def test_find_predicted_row_prints_selection_and_interprets_saved_prediction(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir, component_path, _ = self.setup_run(
                Path(temp_dir),
                [
                    ("part_00000.npz", [30, 31], [[0], [0]]),
                    ("part_00001.npz", [32], [[1]]),
                ],
            )
            response = {
                "source": "groq",
                "summary": "Cautious experimental interpretation.",
            }
            output = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "groq_interpretation_demo",
                    "--run-dir",
                    str(run_dir),
                    "--components",
                    str(component_path),
                    "--find-predicted-row",
                ],
            ), patch.object(
                groq_interpretation_demo,
                "interpret_prediction_with_groq",
                return_value=response,
            ) as interpret, contextlib.redirect_stdout(output):
                result = groq_interpretation_demo.main()

        self.assertEqual(result, 0)
        self.assertEqual(interpret.call_count, 1)
        printed = output.getvalue()
        self.assertIn("Selected row index: 2", printed)
        self.assertIn("Group ID: 32", printed)
        self.assertIn("Predicted gas names: CarbonDioxide_CO2", printed)
        self.assertIn("Cautious experimental interpretation.", printed)
        payload = interpret.call_args.args[0]
        self.assertEqual(
            [record["component_id"] for record in payload["predictions"]], [7]
        )

    def test_explicit_row_index_still_selects_row_from_first_shard(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir, component_path, _ = self.setup_run(
                Path(temp_dir),
                [("part_00000.npz", [40, 41], [[0], [1]])],
            )
            response = {"source": "groq", "summary": "Mock response."}
            output = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "groq_interpretation_demo",
                    "--run-dir",
                    str(run_dir),
                    "--components",
                    str(component_path),
                    "--row-index",
                    "1",
                ],
            ), patch.object(
                groq_interpretation_demo,
                "interpret_prediction_with_groq",
                return_value=response,
            ), contextlib.redirect_stdout(output):
                result = groq_interpretation_demo.main()

        self.assertEqual(result, 0)
        self.assertIn("Selected row index: 1", output.getvalue())
        self.assertIn("Group ID: 41", output.getvalue())

    def test_find_predicted_row_reports_when_no_spectrum_qualifies(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir, component_path, _ = self.setup_run(
                Path(temp_dir),
                [("part_00000.npz", [50], [[0]])],
            )
            output = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "groq_interpretation_demo",
                    "--run-dir",
                    str(run_dir),
                    "--components",
                    str(component_path),
                    "--find-predicted-row",
                ],
            ), patch.object(
                groq_interpretation_demo,
                "interpret_prediction_with_groq",
            ) as interpret, contextlib.redirect_stdout(output):
                result = groq_interpretation_demo.main()

        self.assertEqual(result, 0)
        self.assertIn("No saved spectrum has any thresholded predicted gas.", output.getvalue())
        interpret.assert_not_called()


if __name__ == "__main__":
    unittest.main()
