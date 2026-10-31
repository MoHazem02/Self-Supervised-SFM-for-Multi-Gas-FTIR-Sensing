import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.latent_analysis import (
    _draw_cardinality_matched_pairs,
    build_analysis_summary,
    cosine_neighbor_indices,
    component_presence_matrix,
    create_interactive_figure,
    load_embedding_artifact,
    neighborhood_sensitivity_audit,
    neighborhood_label_jaccard,
    per_gas_neighborhood_analysis,
    reduce_embeddings,
    sample_validation_groups,
    write_embeddings_npz,
    write_neighborhood_sensitivity_artifacts,
    write_json,
)


class LatentAnalysisTests(unittest.TestCase):
    def test_validation_sampling_is_deterministic_unique_and_test_disjoint(self):
        validation = set(range(100, 200))
        test = set(range(200, 220))
        first = sample_validation_groups(validation, test, sample_size=17, seed=91)
        second = sample_validation_groups(validation, test, sample_size=17, seed=91)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), len(set(first.tolist())))
        self.assertEqual(len(first), 17)
        self.assertTrue(set(first).issubset(validation))
        self.assertTrue(set(first).isdisjoint(test))

    def test_validation_sampling_rejects_split_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            sample_validation_groups({1, 2, 3}, {3, 4}, sample_size=2)

    def test_component_presence_uses_ids_without_concentration_eligibility(self):
        group_ids = [10, 11]
        component_ids_by_group = {10: [7, 9], 11: [9]}
        matrix, component_ids, names = component_presence_matrix(
            group_ids, component_ids_by_group, {7: "gas-a", 9: "gas-b"}
        )

        self.assertEqual(component_ids, [7, 9])
        self.assertEqual(names, ["gas-a", "gas-b"])
        self.assertEqual(matrix.tolist(), [[True, True], [False, True]])

    def test_neighborhood_jaccard_and_random_baseline_handle_empty_label_sets(self):
        embeddings = np.asarray(
            [[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99]], dtype=np.float32
        )
        labels = [{1}, {1}, set(), set()]

        result = neighborhood_label_jaccard(
            embeddings, labels, k=1, random_seed=13
        )

        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["represented_component_count"], 1)
        self.assertAlmostEqual(result["neighbor_label_jaccard_mean"], 1.0)
        self.assertGreaterEqual(result["random_pair_label_jaccard_mean"], 0.0)
        self.assertLessEqual(result["random_pair_label_jaccard_mean"], 1.0)
        self.assertEqual(result["random_pair_count"], 4)
        self.assertEqual(result["empty_empty_jaccard_convention"], 1.0)

    def test_embeddings_and_manifest_metadata_are_saved_without_spectra(self):
        groups = [30, 31]
        embeddings = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        group_labels = {30: [5, 6], 31: [6]}
        manifest = {
            "checkpoint": "outputs/m2/full_train_5epochs/best.pt",
            "normalizer": "outputs/m2/full_train_5epochs/normalizer.npz",
            "split": {"seed": 42, "validation_group_count": 100_000},
            "sample_size": 2,
            "random_seeds": {"sampling": 2027, "umap": 42, "tsne": 42},
            "dimensionality_reduction": {
                "umap": {"n_neighbors": 15},
                "tsne": {"perplexity": 30},
            },
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            temp_path = Path(temporary_directory)
            artifact = temp_path / "embeddings.npz"
            manifest_path = temp_path / "manifest.json"
            write_embeddings_npz(
                artifact, embeddings, groups, [1_000, 1_100], group_labels
            )
            write_json(manifest_path, manifest)
            with np.load(artifact) as saved:
                self.assertEqual(saved["embeddings"].shape, (2, 2))
                self.assertEqual(saved["group_ids"].tolist(), groups)
                self.assertEqual(saved["component_label_offsets"].tolist(), [0, 2, 3])
                self.assertEqual(saved["component_label_ids"].tolist(), [5, 6, 6])
                self.assertNotIn("spectra", saved.files)
            self.assertEqual(
                json.loads(manifest_path.read_text(encoding="utf-8")), manifest
            )

        summary = build_analysis_summary(
            groups, group_labels, {5: "gas-a", 6: "gas-b"}, {}
        )
        self.assertEqual(summary["selected_group_count"], 2)
        self.assertEqual(summary["represented_component_count"], 2)
        self.assertEqual(summary["component_frequencies"][0]["name"], "gas-b")

    def test_umap_and_tsne_return_finite_two_dimensional_coordinates(self):
        rng = np.random.default_rng(2027)
        embeddings = np.ascontiguousarray(
            rng.normal(size=(48, 12)).astype(np.float32)
        )

        umap_coordinates, tsne_coordinates = reduce_embeddings(
            embeddings,
            seed=42,
            umap_parameters={"n_neighbors": 10, "min_dist": 0.1, "metric": "cosine"},
            tsne_parameters={"perplexity": 8.0, "iterations": 250},
            tsne_seed=42,
        )

        self.assertEqual(umap_coordinates.shape, (48, 2))
        self.assertEqual(tsne_coordinates.shape, (48, 2))
        self.assertTrue(np.isfinite(umap_coordinates).all())
        self.assertTrue(np.isfinite(tsne_coordinates).all())
        self.assertEqual(umap_coordinates.dtype, np.float32)
        self.assertEqual(tsne_coordinates.dtype, np.float32)

    def test_reduction_accepts_duplicate_rows_and_non_contiguous_input(self):
        rng = np.random.default_rng(2028)
        base = rng.normal(size=(40, 16)).astype(np.float32)
        base[1] = base[0]
        embeddings = base[:, ::2]
        self.assertFalse(embeddings.flags.c_contiguous)

        umap_coordinates, tsne_coordinates = reduce_embeddings(
            embeddings,
            seed=17,
            umap_parameters={"n_neighbors": 8},
            tsne_parameters={"perplexity": 5.0, "iterations": 250},
            tsne_seed=17,
        )

        self.assertEqual(umap_coordinates.shape, (40, 2))
        self.assertEqual(tsne_coordinates.shape, (40, 2))
        self.assertTrue(np.isfinite(umap_coordinates).all())
        self.assertTrue(np.isfinite(tsne_coordinates).all())

    def test_invalid_embedding_inputs_have_clear_errors(self):
        invalid_inputs = (
            (np.ones((2, 4), dtype=np.float32), "At least three samples"),
            (np.ones((4, 1), dtype=np.float32), "at least two features"),
            (np.asarray([[1, 0], [np.nan, 1], [1, 1]]), "NaN or infinite"),
            (np.asarray([[1, 0], [np.inf, 1], [1, 1]]), "NaN or infinite"),
            (np.zeros((4, 3), dtype=np.float32), "zero-norm"),
            (np.asarray([["a", "b"], ["c", "d"], ["e", "f"]]), "real numeric"),
        )
        for values, expected_message in invalid_inputs:
            with self.subTest(expected_message=expected_message):
                with self.assertRaisesRegex(ValueError, expected_message):
                    reduce_embeddings(values)

    def test_reduction_rejects_neighbor_and_perplexity_values_outside_sample_size(self):
        embeddings = np.random.default_rng(77).normal(size=(12, 4)).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "n_neighbors"):
            reduce_embeddings(
                embeddings,
                umap_parameters={"n_neighbors": 12},
                tsne_parameters={"perplexity": 3.0, "iterations": 250},
            )
        with self.assertRaisesRegex(ValueError, "perplexity"):
            reduce_embeddings(
                embeddings,
                umap_parameters={"n_neighbors": 5},
                tsne_parameters={"perplexity": 12.0, "iterations": 250},
            )

    def test_reduced_coordinates_remain_compatible_with_offline_plot_artifact(self):
        import tempfile

        coordinates = np.asarray([[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]])
        labels = np.asarray([[True], [False], [True]])
        figure = create_interactive_figure(
            coordinates,
            group_ids=[1, 2, 3],
            representative_row_indices=[10, 20, 30],
            labels=labels,
            component_ids=[7],
            component_names=["gas-a"],
            title="Synthetic UMAP",
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            html_path = Path(temporary_directory) / "umap.html"
            figure.write_html(html_path, include_plotlyjs=True, full_html=True)
            html = html_path.read_text(encoding="utf-8")

        self.assertIn("Plotly.newPlot", html)
        self.assertNotIn('<script src="https://', html)
        self.assertIn("Group ID: 1", html)

    def test_sensitivity_excludes_both_empty_but_retains_one_empty_pairs(self):
        embeddings = np.asarray(
            [[1.0, 0.0], [0.999, 0.01], [0.0, 1.0], [0.01, 0.999]],
            dtype=np.float32,
        )
        labels = [set(), set(), {4}, {4}]
        neighbors = cosine_neighbor_indices(embeddings, k=1)

        result = neighborhood_sensitivity_audit(
            embeddings, labels, k=1, random_seed=11, neighbor_indices=neighbors
        )
        observed = result["nearest_neighbor_pairs"]

        self.assertEqual(observed["pair_count"], 4)
        self.assertEqual(observed["both_empty_count"], 2)
        self.assertEqual(observed["exactly_one_empty_count"], 0)
        self.assertAlmostEqual(observed["mean_jaccard_including_both_empty"], 1.0)
        self.assertAlmostEqual(observed["mean_jaccard_excluding_both_empty"], 1.0)
        random_pairs = result["random_pairs"]
        self.assertEqual(random_pairs["pair_count"], observed["pair_count"])
        self.assertEqual(
            random_pairs["pair_count_excluding_both_empty"],
            random_pairs["pair_count"] - random_pairs["both_empty_count"],
        )
        endpoint_cardinality = result["observed_endpoint_cardinalities"]
        self.assertEqual(len(endpoint_cardinality["query"]), observed["pair_count"])
        self.assertEqual(len(endpoint_cardinality["neighbor"]), observed["pair_count"])
        self.assertEqual(
            sum(
                item["pair_count"]
                for item in result["observed_endpoint_cardinality_pair_counts"]
            ),
            observed["pair_count"],
        )
        matched = result["cardinality_matched_random_pairs"]
        self.assertEqual(matched["attempted_pair_count"], observed["pair_count"])
        self.assertEqual(matched["unmatched_pair_count"], 0)

    def test_sensitivity_keeps_one_empty_pairs_as_zero_after_exclusion(self):
        embeddings = np.asarray([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
        labels = [set(), {1}, {1, 2}]
        neighbors = np.asarray([[0, 1], [1, 0], [2, 1]], dtype=np.int64)
        result = neighborhood_sensitivity_audit(
            embeddings,
            labels,
            k=1,
            random_seed=11,
            neighbor_indices=neighbors,
        )
        observed = result["nearest_neighbor_pairs"]
        self.assertEqual(observed["both_empty_count"], 0)
        self.assertEqual(observed["exactly_one_empty_count"], 2)
        self.assertAlmostEqual(observed["mean_jaccard_including_both_empty"], 1 / 6)
        self.assertAlmostEqual(observed["mean_jaccard_excluding_both_empty"], 1 / 6)

    def test_cardinality_matched_pairs_are_deterministic_and_distinct(self):
        sample_cardinalities = np.asarray([0, 0, 1, 1, 2, 2])
        query_cardinalities = np.asarray([0, 1, 2, 0, 1])
        neighbor_cardinalities = np.asarray([1, 2, 0, 0, 1])
        first = _draw_cardinality_matched_pairs(
            query_cardinalities,
            neighbor_cardinalities,
            sample_cardinalities,
            np.random.default_rng(2029),
        )
        second = _draw_cardinality_matched_pairs(
            query_cardinalities,
            neighbor_cardinalities,
            sample_cardinalities,
            np.random.default_rng(2029),
        )

        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[2], 0)
        self.assertTrue(np.all(first[0] != first[1]))
        np.testing.assert_array_equal(sample_cardinalities[first[0]], query_cardinalities)
        np.testing.assert_array_equal(sample_cardinalities[first[1]], neighbor_cardinalities)

    def test_cardinality_matching_reports_unavailable_cardinalities(self):
        matched_left, matched_right, unmatched = _draw_cardinality_matched_pairs(
            np.asarray([3, 0]),
            np.asarray([0, 8]),
            np.asarray([0, 0, 1]),
            np.random.default_rng(42),
        )

        self.assertEqual(unmatched, 2)
        self.assertEqual(matched_left.size, 0)
        self.assertEqual(matched_right.size, 0)

    def test_per_gas_metrics_handle_multi_label_rare_and_absent_components(self):
        presence = np.asarray(
            [
                [True, True, False],
                [True, False, False],
                [True, True, False],
                [False, False, False],
            ],
            dtype=np.bool_,
        )
        neighbors = np.asarray(
            [
                [0, 1, 2],
                [1, 0, 2],
                [2, 0, 1],
                [3, 2, 0],
            ],
            dtype=np.int64,
        )

        rows = per_gas_neighborhood_analysis(
            neighbors,
            presence,
            component_ids=[10, 11, 12],
            component_names=["gas-a", "gas-b", "absent-gas"],
            minimum_support=3,
        )

        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0]["meets_minimum_support"])
        self.assertAlmostEqual(rows[0]["global_prevalence"], 0.75)
        self.assertAlmostEqual(rows[0]["neighbor_presence_rate"], 1.0)
        self.assertAlmostEqual(rows[0]["random_pair_expected_neighbor_presence_rate"], 2 / 3)
        self.assertFalse(rows[1]["meets_minimum_support"])
        self.assertEqual(rows[1]["positive_sample_support"], 2)
        self.assertFalse(rows[2]["meets_minimum_support"])
        self.assertEqual(rows[2]["positive_sample_support"], 0)
        self.assertIsNone(rows[2]["neighbor_presence_rate"])
        self.assertEqual(rows[2]["random_pair_expected_neighbor_presence_rate"], 0.0)
        self.assertIsNone(rows[2]["enrichment_ratio_vs_random_pair_expectation"])

    def test_visual_dropdown_has_binary_multi_label_options_up_to_configured_max(self):
        coordinates = np.arange(12, dtype=np.float32).reshape(6, 2)
        presence = np.zeros((6, 18), dtype=np.bool_)
        presence[0, :3] = True
        for component in range(18):
            presence[component % 6, component] = True
        figure = create_interactive_figure(
            coordinates,
            group_ids=list(range(6)),
            representative_row_indices=list(range(100, 106)),
            labels=presence,
            component_ids=list(range(18)),
            component_names=[f"gas-{index}" for index in range(18)],
            title="Synthetic multi-label",
        )
        buttons = figure.layout.updatemenus[0].buttons
        gas_buttons = [button for button in buttons if "present/absent" in button.label]

        self.assertEqual(len(gas_buttons), 15)
        self.assertIn("gas-0 present/absent", [button.label for button in gas_buttons])
        gas_option = gas_buttons[0]
        self.assertEqual(
            gas_option.args[0]["marker.colorbar.tickvals"][0],
            [0, 1],
        )
        self.assertEqual(
            gas_option.args[0]["marker.colorbar.ticktext"][0],
            ["Absent", "Present"],
        )
        self.assertIn("Group ID: 0", figure.data[0].text[0])
        self.assertIn("Representative row: 100", figure.data[0].text[0])
        self.assertIn("gas-1", figure.data[0].text[0])

    def test_sensitivity_artifacts_and_manifest_metadata(self):
        sensitivity = {
            "sample_count": 3,
            "random_seed": 77,
            "nearest_neighbor_pairs": {"pair_count": 30},
        }
        gas_rows = [
            {
                "component_id": 8,
                "component_name": "gas-x",
                "positive_sample_support": 2,
                "minimum_support": 20,
                "meets_minimum_support": False,
                "global_prevalence": 2 / 3,
                "positive_query_neighbor_count": 1,
                "positive_query_neighbor_comparisons": 4,
                "neighbor_presence_rate": 0.25,
                "random_pair_expected_neighbor_presence_rate": 0.5,
                "enrichment_ratio_vs_random_pair_expectation": 0.5,
                "interpretation_note": "descriptive",
            }
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({"sample_size": 3, "existing_field": "keep"}),
                encoding="utf-8",
            )
            sensitivity_path, csv_path, updated_manifest_path = (
                write_neighborhood_sensitivity_artifacts(
                    root,
                    sensitivity,
                    gas_rows,
                    manifest_path,
                    {"k": 10, "minimum_support": 20, "random_seed": 77},
                )
            )
            saved_sensitivity = json.loads(sensitivity_path.read_text(encoding="utf-8"))
            saved_manifest = json.loads(updated_manifest_path.read_text(encoding="utf-8"))
            csv_text = csv_path.read_text(encoding="utf-8")

        self.assertEqual(saved_sensitivity, sensitivity)
        self.assertIn("gas-x", csv_text)
        self.assertEqual(saved_manifest["existing_field"], "keep")
        self.assertTrue(saved_manifest["neighborhood_sensitivity_audit"]["results_generated"])
        self.assertEqual(saved_manifest["neighborhood_sensitivity_audit"]["random_seed"], 77)

    def test_embedding_artifact_loader_restores_posthoc_component_presence(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact_path = Path(temporary_directory) / "embeddings.npz"
            write_embeddings_npz(
                artifact_path,
                np.asarray([[1, 0], [0, 1], [1, 1]], dtype=np.float32),
                [40, 41, 42],
                [100, 101, 102],
                {40: [2, 3], 41: [], 42: [3]},
            )
            loaded = load_embedding_artifact(artifact_path, {2: "gas-a", 3: "gas-b"})

        self.assertEqual(loaded["embeddings"].shape, (3, 2))
        self.assertEqual(loaded["group_ids"].tolist(), [40, 41, 42])
        self.assertEqual(loaded["presence"].tolist(), [[True, True], [False, False], [False, True]])


if __name__ == "__main__":
    unittest.main()
