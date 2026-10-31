# Final interactive report

The generated report is [`final_interactive_report.html`](./final_interactive_report.html).
It is a standalone HTML file with Plotly JavaScript embedded locally; it can
be opened directly in a modern browser without a web server or internet
connection.

## Rebuild

From the repository root, activate the existing project Anaconda environment
and run:

```powershell
conda activate dlclass
python scripts/build_final_report.py
```

The builder consumes saved artifacts only. It does not train models, run
inference, regenerate embeddings, or rerun dimensionality reduction.

## Contents

The report covers the project design and dataset, MAE pretraining,
reconstruction results, downstream detection and concentration regression,
the historical 23-scenario robustness benchmark, M5-A latent analysis, and
the optional LLM interpretation layer. Limitations and interpretation
cautions are included alongside the relevant results.

The scenario-level regression summary groups MAE and RMSE together for each
model, supports filtering by scenario name, and changes to compact metric
cards on smaller screens. The complete per-gas results remain in their
supplementary CSV artifacts rather than being expanded into an oversized HTML
table.
