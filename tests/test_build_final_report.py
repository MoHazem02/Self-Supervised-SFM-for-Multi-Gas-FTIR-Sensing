import unittest

from scripts.build_final_report import extract_plotly_html, render_scenario_summary_table


class FinalReportPlotTests(unittest.TestCase):
    def test_extracts_graph_initializer_and_single_plotly_bundle(self):
        source = """
<html><head>
<script>/**
* plotly.js v2.35.2
*/ Plotly.newPlot("unrelated", [], {}, {});</script>
</head><body>
<div id="latent-umap" class="plotly-graph-div" style="height:100%;width:100%;"></div>
<script>if (document.getElementById("latent-umap")) {
  Plotly.newPlot("latent-umap", [{"x":[1,2],"y":[3,4]}], {}, {"responsive":true});
}</script>
</body></html>
"""

        graph_div, initializer, bundle = extract_plotly_html(source)

        self.assertIn('id="latent-umap"', graph_div)
        self.assertIn("</div>", graph_div)
        self.assertIn('Plotly.newPlot("latent-umap"', initializer)
        self.assertNotIn("unrelated", initializer)
        self.assertIn("plotly.js v2.35.2", bundle)

    def test_missing_initializer_for_graph_is_reported(self):
        source = """
<script>/**
* plotly.js v2.35.2
*/</script>
<div id="latent-tsne" class="plotly-graph-div"></div>
<script>Plotly.newPlot("different-graph", [], {}, {});</script>
"""
        with self.assertRaisesRegex(ValueError, "exactly one Plotly initializer"):
            extract_plotly_html(source)

    def test_scenario_summary_pairs_metrics_by_model(self):
        rows = [
            {
                "distortion": "clean",
                "severity": "0.0",
                "method": method,
                "concentration_macro_mae_ppm": mae,
                "concentration_macro_rmse_ppm": rmse,
            }
            for method, mae, rmse in (
                ("PLSR_transmittance", "1234.5", "2345.6"),
                ("PLSR_absorbance", "2345.6", "3456.7"),
                ("pretrained_frozen", "3456.7", "4567.8"),
            )
        ]

        rendered = render_scenario_summary_table(rows)

        self.assertIn("PLSR · Transmittance", rendered)
        self.assertIn("PLSR · Absorbance", rendered)
        self.assertIn("Pretrained · Frozen", rendered)
        self.assertIn("1,234.50", rendered)
        self.assertIn("4,567.80", rendered)
        self.assertIn('data-label="PLSR · Transmittance"', rendered)
        self.assertIn("class=\"scenario-family\">Clean", rendered)
        self.assertEqual(rendered.count("<th>"), 4)
        self.assertNotIn("<td>1234.5</td>", rendered)


if __name__ == "__main__":
    unittest.main()
