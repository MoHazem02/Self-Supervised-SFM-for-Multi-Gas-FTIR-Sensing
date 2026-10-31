# Self-Supervised Spectral Foundation Modeling

**Multi-gas FTIR sensing with a masked spectral autoencoder**

This repository investigates whether self-supervised reconstruction of
synthetic FTIR spectra can produce useful features for multi-label gas
identification and concentration regression. It includes a group-aware data
pipeline, a pretrained 1D Transformer masked autoencoder (MAE), frozen-encoder
downstream evaluation, PLSR baselines, robustness analyses, a post-hoc latent
representation study, and an optional Groq interpretation layer.

> **Research prototype only.** The supplied dataset is synthetic and detection
> precision is low. Outputs are not validated for real instruments, operational
> decisions, health guidance, or safety use.

## Results at a glance

- **Dataset:** 3 million spectra, 1 million groups, three related spectra per
  group, and 257 spectral channels.
- **Split:** deterministic group-aware 80/10/10 train/validation/test split;
  members of a group never cross partitions.
- **Pretraining:** five-epoch MAE checkpoint at
  `outputs/m2/full_train_5epochs/best.pt`; its training-fitted normalizer is
  stored alongside it.
- **Downstream:** a frozen pretrained encoder with multi-label detection and
  concentration heads. Only eligible finite ppm labels are used for regression;
  component presence remains available for ODS-scale labels.
- **Latent analysis:** 5,000 validation groups, seeded UMAP and t-SNE plots,
  plus an artifact-only neighborhood sensitivity audit. The adjusted
  10-neighbor label Jaccard is **0.116852**, versus **0.062333** for the
  cardinality-matched random reference. This is descriptive—not classification
  accuracy or proof of gas separability.
- **Final report:** [open the self-contained interactive report](reports/final_interactive_report.html).
  Its charts work offline and its scenario summary is searchable.

For verified milestone status, interpretation cautions, and current next
steps, see [PROJECT_STATE.md](PROJECT_STATE.md). For latent-analysis methods
and artifact details, see [docs/M5A_LATENT_ANALYSIS.md](docs/M5A_LATENT_ANALYSIS.md).

## Repository map

| Path | Purpose |
|---|---|
| `src/` | Data, preprocessing, MAE, and encoder modules |
| `scripts/` | Reusable pretraining, downstream, analysis, and report scripts |
| `notebooks/` | M0/M1/M2/M3/M4/M5-A notebooks for manual workflows |
| `tests/` | Focused unit tests for data, model, analysis, and interpretation code |
| `Internship_Spectra_3M/data/` | Supplied HDF5 spectra and dataset metadata |
| `outputs/` | Saved model checkpoints, evaluation results, and analysis artifacts |
| `reports/final_interactive_report.html` | Generated, standalone HTML report |
| `PROJECT_SPEC.md` | Assignment requirements and dataset specification |
| `IMPLEMENTATION_PLAN.md` | Implementation plan and technical design |
| `PROJECT_STATE.md` | Current milestone state and verified results |

The full data files and experiment outputs may be distributed separately from
the source repository. Use the supplied files in their documented locations;
do not substitute test data when reproducing reported metrics.

## Open the report

The report is self-contained and does not require a web server or external
CDN:

1. Open `reports/final_interactive_report.html` in a browser.
2. Use the left navigation to jump between sections.
3. Hover over charts for details; use Plotly controls to pan, zoom, reset, or
   download a chart.
4. Filter the 23-scenario regression summary by terms such as `noise`,
   `drift`, `shift`, or `dropout`.

To rebuild it from saved artifacts, activate the project's existing Anaconda
environment (called `dlclass` in the project setup), open a terminal at the
repository root, and run:

```powershell
conda activate dlclass
python scripts/build_final_report.py
```

The report builder reads persisted results only. It does **not** train or run
inference, extract embeddings, or recompute UMAP/t-SNE. It requires the
artifacts referenced in `scripts/build_final_report.py`; missing artifacts
produce a clear error.

## Environment and data

Use the existing project Anaconda environment where possible; avoid
unrequested package upgrades. Training and embedding extraction require the
project's PyTorch/HDF5 stack. CUDA is required by the M2 pretraining notebook
and that notebook fails clearly when CUDA is unavailable. The M5-A analysis
supports CPU as a fallback.

The expected dataset layout is:

```text
Internship_Spectra_3M/
├── data/
│   ├── spectra_0000.h5
│   └── ... spectra_0099.h5
├── components.json
└── manifest.json
```

Before any long workflow, confirm the expected data and corresponding
checkpoints/normalizers exist. The HDF5 records contain spectra, validity
masks, group IDs, and variable-length component/concentration labels. Invalid
channels are placeholders and must be excluded by their validity masks.
Always split by `group_id` to prevent leakage between related spectra.

Optional integrations use separate dependency files:

```powershell
python -m pip install -r requirements-m5.txt
python -m pip install -r requirements-llm.txt
```

Install optional packages only when needed. NumPy should remain managed by
Conda in the analysis environment; see the M5-A notebook setup cell and
[its methods guide](docs/M5A_LATENT_ANALYSIS.md) for known binary-compatibility
troubleshooting.

## Manual analysis workflows

The notebooks are designed for VS Code/Jupyter. Select the project's existing
Python environment, open the relevant notebook, and follow its setup and
execution instructions.

| Notebook | Workflow |
|---|---|
| `notebooks/00_m0_visual_audit.ipynb` | Data and split visual audit |
| `notebooks/01_mae_smoke_test.ipynb` | MAE smoke test and bounded reconstruction benchmark |
| `notebooks/02_self_supervised_pretraining.ipynb` | M2 pretraining; training cells are explicitly manual |
| `notebooks/03_downstream_gas_identification.ipynb` | Frozen-encoder downstream training/evaluation |
| `notebooks/05a_latent_space_analysis.ipynb` | M5-A embeddings, visualizations, and artifact-only sensitivity audit |

Do not run expensive cells just to inspect saved results. In the M5-A
notebook's fresh-kernel artifact-only audit, run `m5a-setup` and
`m5a-sensitivity-audit`; do not rerun extraction or dimensionality reduction
unless intentionally regenerating those artifacts. Exact notebook cell IDs and
artifact paths are documented in
[docs/M5A_LATENT_ANALYSIS.md](docs/M5A_LATENT_ANALYSIS.md).

## Tests and report generation

Run the unit tests from the project root using the selected environment:

```powershell
conda activate dlclass
python -m unittest discover -s tests -v
```

The tests use small synthetic inputs where possible; they do not train on the
full dataset. To validate report changes, run the focused report tests and
regenerate the HTML:

```powershell
python -m unittest discover -s tests -p test_build_final_report.py -v
python scripts/build_final_report.py
```

## Optional Groq interpretation

The Groq integration is optional and receives a limited set of already
generated structured predictions, not raw spectra. Credentials belong in a
local `.env` file and must never be committed. See
[docs/GROQ_INTERPRETATION.md](docs/GROQ_INTERPRETATION.md) for setup,
validation, and safety-related limitations.

## Scientific and evaluation caveats

- Synthetic-data performance does not establish performance on real FTIR
  instruments, gas mixtures, or deployment conditions.
- Group-aware partitioning is essential because each group contains three
  related measurements.
- ODS-scale component labels can support gas-presence labels but are not ppm
  concentration targets.
- The latest detector has a substantial false-positive burden; do not treat
  predictions as confirmed detections.
- UMAP/t-SNE are exploratory projections. Neighborhood and per-gas statistics
  are post-hoc descriptive diagnostics, not supervised accuracy metrics.
- The latest downstream model has not been evaluated across the complete
  historical robustness suite; historical results must not be attributed to
  the latest checkpoint.

Consult [PROJECT_STATE.md](PROJECT_STATE.md) for current evidence and pending
work before making claims based on this repository.