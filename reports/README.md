# Final Interactive Report

## View

Open `final_interactive_report.html` in a modern browser. The generated file embeds Plotly and all plot data; no web server, Python process, CDN, or network access is required.

From the repository root on Windows:

```bat
start reports\final_interactive_report.html
```

## Rebuild

From the repository root, run:

```bat
python scripts\build_final_report.py
```

The script only reads completed experiment artifacts and generates the HTML report. It does not train models, perform inference, regenerate embeddings/UMAP/t-SNE, or rerun benchmarks. It fails if a required artifact is missing or a numerical provenance check fails.

The validation script checks the report for embedded Plotly, required sections, known scientific values, model/version caveats, and prohibited external resource references:

```bat
python scripts\validate_final_report.py
python -m py_compile scripts/build_final_report.py scripts/validate_final_report.py
git diff --check
```

Visual browser inspection is recommended after every rebuild; static validation cannot prove that every interactive control behaves correctly in every browser.

## Artifact provenance

- Pretraining history and reconstruction benchmarks: `outputs/m2/full_train_5epochs/`.
- Current downstream metrics: `outputs/m3/downstream_10pct_full_pretrain/`.
- Historical 23-scenario comparisons: `outputs/m5/classical_benchmark_10pct/`.
- Latent plots and neighborhood audit: `outputs/m5/latent_analysis/`.
- LLM integration status: `GROQ_LLM_INTEGRATION.md` and `PROJECT_STATE.md`.

Current five-epoch results and historical benchmark results are deliberately separated. The current checkpoint does not have a complete 23-scenario degradation evaluation.