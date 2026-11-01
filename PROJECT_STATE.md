# PROJECT STATE — Si-Ware Self-Supervised Spectral Foundation Modeling

> **Last updated:** 2026-11-01
> **Current milestone:** M5-A latent visualizations and sensitivity audit are generated; the standalone final report is polished, with working UMAP/t-SNE and a responsive scenario summary.

## Current project summary

The project builds and evaluates a masked spectral autoencoder (MAE) for
multi-gas FTIR data, followed by frozen-encoder gas detection and concentration
regression, PLSR baselines, and an optional Groq interpretation layer. M0–M4
and M6 are complete. M5-A embedding extraction and UMAP/t-SNE visualizations
have been generated from the saved validation artifact. The original
neighborhood metric and a separate empty-label/cardinality/per-gas sensitivity
audit have both been run on the 5,000 saved validation embeddings. M5-B's
self-contained interactive HTML report is generated and its embedded plots
and report layout have been browser-checked.
The latest detector has low precision and is experimental; it is not suitable
for safety-critical use.

## Dataset and method

- 3,000,000 spectra in 100 HDF5 files; each of 1,000,000 groups contains three
  related spectra. There are 257 spectral channels and variable-length gas
  labels with validity masks.
- Group-aware deterministic 80/10/10 train/validation/test split, seed 42;
  group members stay in one partition.
- MAE: 1D Transformer encoder (four layers, four heads, embedding dimension
  128, feed-forward dimension 512), 25% valid-channel masking, and a
  lightweight Transformer decoder. Random-point and contiguous-span masking
  are supported.
- Downstream input is the frozen pretrained encoder with detection and
  concentration-regression heads. Training uses a deterministic 10% labeled
  training-group sample. Presence labels can include ODS labels; ppm regression
  uses finite positive ppm observations and excludes ODS-only labels.
- Active downstream evaluation uses the pretrained-frozen model only. No
  additional from-scratch training is planned. Historical from-scratch results
  remain supplementary comparisons in archived benchmark outputs.

## Milestone tracker

| Milestone | Description | Status |
|---|---|---|
| **M0** | Environment and data loading | ✅ Completed |
| **M1** | Preprocessing, normalizer, and 1D MAE backbone | ✅ Completed |
| **M2** | Self-supervised pretraining | ✅ Completed |
| **M3** | Downstream gas identification and concentration regression | ✅ Completed |
| **M4** | PLSR baseline and distortion evaluation suite | ✅ Completed |
| **M5-A** | Latent-space visualizations and neighborhood sensitivity | ✅ Generated and documented |
| **M5-B** | Final interactive HTML report | ✅ Generated and browser-checked |
| **M6** | LLM explainer and end-to-end smoke test | ✅ Completed |

Prior full-project verification: **103/103 tests passed** before M5-A was
added. Focused M5-A and report-builder checks are recorded below.

## Completed model training and evaluation

### M0 — Environment and data loading

- Dataset audit, HDF5 loader, group-aware deterministic split, validity-mask
  handling, variable-length labels, and visual audit notebook are complete.
- The visual audit is in `notebooks/00_m0_visual_audit.ipynb`; generated audit
  artifacts are under `outputs/m0_audit/`.

### M1 — Preprocessing and MAE

- Spectral preprocessing and training-only normalization are implemented.
- The 1D Transformer MAE supports random-point and contiguous-span masking.
- A target-leakage issue was corrected: masked inputs are hidden from the
  encoder, and the decoder uses visible spectral context. Regression tests
  cover the correction.
- The earlier bounded reconstruction benchmark remains available under
  `outputs/m1_benchmark/`; it is historical and not a substitute for M2
  full-partition results.

### M2 — Full-partition self-supervised pretraining

- Fresh span-masking run completed on all **800,000 training groups
  (2,400,000 spectra)** for **5 epochs**. The fixed validation sample contains
  **10,000 groups (30,000 spectra)**. Test groups were not used for training or
  normalizer fitting.
- Final training loss: **0.115009**. Final validation loss: **0.103364**.
- Same-mask validation reconstruction MAE: **0.00073549**.
- The full-partition checkpoint and training-only normalizer are in
  `outputs/m2/full_train_5epochs/`; see the artifact table below.
- The earlier 10% proof-of-concept run remains preserved at
  `outputs/m2/proof_10pct_span/`. It is not the checkpoint used by the latest
  downstream experiment.

### M3 — Latest frozen-pretrained downstream experiment

- The latest run uses the full-data M2 checkpoint, a frozen encoder, trainable
  detection and concentration-regression heads, a 10% labeled training sample
  (79,521 groups; 238,563 rows), and 5 downstream epochs.
- Validation monitoring uses a fixed 10,000-group subset. Detection thresholds
  are selected with validation data only; test labels are not used to select
  thresholds.
- Test detection results on 298,179 labeled rows and 108 supported classes:
  macro F1 **0.1179**, micro F1 **0.1212**, precision **0.0677**, and recall
  **0.5772**. The low precision indicates a substantial false-positive
  problem.
- The matched ODS-free ppm regression audit reports macro MAE **723.08 ppm**,
  mean per-gas R² **0.2725**, and positive R² for **94 of 108** supported gases.
  Macro RMSE is not recorded in the saved test metrics. Regression eligibility is narrower than
  detection eligibility: only usable positive ppm labels are scored; ODS-only
  observations are excluded. These figures are distinct from detection
  metrics.
- The implementation uses `log10(ppm)` targets and `10**prediction` inverse
  for the trained neural checkpoint. The original project specification's
  `log10(ppm + 1)` formulation is not the transform used by this checkpoint;
  do not change only the reporting inverse and thereby misstate its outputs.

### M4 — PLSR and distortion evaluation

- PLSR transmittance and absorbance variants were benchmarked on the 10%
  labeled training subset. The historical benchmark includes 23 clean/degraded
  scenarios covering noise, polynomial drift, channel shifts, and channel
  dropout.
- Historical benchmark artifacts are in
  `outputs/m5/classical_benchmark_10pct/`. The report there includes saved
  comparisons with earlier frozen-pretrained and from-scratch neural results.
- **Important scope caveat:** those historical robustness results do not
  establish that the latest five-epoch M3 checkpoint was evaluated across all
  23 scenarios. Do not attribute the older benchmark numbers to the latest
  checkpoint.
- Historical from-scratch results are retained only as supplementary evidence;
  further scratch training is not planned.

### M5-A — Latent-space visualizations and sensitivity audit generated

- A manual analysis pipeline is implemented in
  `notebooks/05a_latent_space_analysis.ipynb` and
  `scripts/latent_analysis.py`. It loads the existing
  `outputs/m2/full_train_5epochs/best.pt` checkpoint and matching
  `normalizer.npz`; it does not refit normalization.
- The pipeline deterministically samples up to 5,000 groups from the
  seed-42 validation partition (sampling seed 2027), verifies that groups are
  unique and test-disjoint, and uses the earliest indexed spectrum from each
  three-row group. Sibling component identities are checked.
- Extraction is designed to use complete, unmasked spectra and validity masks,
  with the same saved channel normalization and valid-token mean pooling used
  by the frozen downstream encoder. Gas identities are retrieved after
  extraction and used only for post-hoc interpretation; no test spectra or
  labels are read.
- The notebook implements seeded UMAP and t-SNE plots, offline self-contained
  Plotly HTML, component-presence/count coloring, and a 10-nearest-neighbor
  label-set Jaccard diagnostic. Individual gas coloring is binary
  presence/absence, independent across gases, and offers up to 15 frequent
  gases.
- UMAP uses deterministic exact cosine neighbors precomputed with
  scikit-learn, bypassing the PyNNDescent approximate random-projection forest
  path that failed with the tested PyNNDescent/Numba combination. UMAP's normal
  two-dimensional graph embedding remains in use; the precomputed neighbor
  index is for fitting only (new-sample transform is not used).
- The artifact-only sensitivity audit has been run on the saved 5,000 groups.
  Of 5,000 samples, 23 (0.460%) have empty label sets. Across 50,000 observed
  query-neighbor pairs, 55 (0.110%) are both-empty and 212 (0.424%) have
  exactly one empty endpoint. Observed mean Jaccard is 0.117823 with the
  original both-empty=1 convention and 0.116852 when both-empty pairs are
  excluded; one-empty pairs remain with score zero.
- With the same both-empty exclusion, ordinary random-pair Jaccard is
  0.057742. The endpoint-cardinality-matched random result is 0.062333 across
  50,000 matched pairs; 0 pairs were unmatched. These are descriptive
  validation-set comparisons, not significance tests. The original
  `neighborhood_summary.json` baseline (0.057708) is retained unchanged and
  used its separately recorded baseline generation; do not conflate it with
  the sensitivity audit's seed-2031 random-pair sample.
- Per-gas analysis contains 1,686 represented components; 108 meet the
  minimum support of 20 selected groups. The CSV reports positive support,
  prevalence, conditional neighbor-presence rate, distinct-random-partner
  expectation, and enrichment ratio. A high enrichment is not evidence of
  classification accuracy or separability; no confidence intervals or
  multiple-comparison correction are provided. Consult the dedicated
  `docs/M5A_LATENT_ANALYSIS.md` before interpreting or extending these results.
- Saved artifacts are present under `outputs/m5/latent_analysis/`: embeddings
  and post-hoc labels, updated manifest, original and sensitivity summaries,
  per-gas CSV, original UMAP/t-SNE HTML, and versioned gas15 UMAP/t-SNE HTML.
  The sensitivity run read the existing NPZ artifact and did not rerun
  extraction, model inference, UMAP, t-SNE, or training.
- The final report embeds the saved UMAP and t-SNE graph divs and their matching
  initialization scripts with one local Plotly.js runtime. The previous report
  parser accidentally extracted Plotly's library source instead of each
  figure's initializer, leaving the latent charts blank; this extraction bug
  is fixed and browser-checked. The 1,686-row component table was removed;
  the concise top-40 enrichment chart remains and the complete statistics stay
  available in the supplementary CSV.
- Optional plotting dependencies are listed in `requirements-m5.txt`; NumPy
  remains managed by Anaconda rather than being overlaid by pip. The setup cell
  checks the NumPy/PyTorch bridge and h5py import before project code runs, and
  reports a repair command if binary packages are inconsistent. The environment
  used for the original UMAP approximate-neighbor failure was Python 3.9 with
  UMAP 0.5.7, PyNNDescent 0.7.0, Numba 0.60.0, and llvmlite 0.43.0.

### M6 — Groq interpretation layer

- Optional Groq SDK integration uses `GROQ_API_KEY`, configurable
  `GROQ_MODEL`, and defaults to `qwen/qwen3.8-27b`. The user reports that a
  live request returned `source: "groq"`.
- The current request uses JSON Object Mode, with the four-field response
  contract validated locally. Deterministic fallback, sanitized error
  diagnostics, and safety warnings remain in place.
- The LLM context is limited to eight selected thresholded predictions; the
  application preserves the complete detector output and numeric estimates.
  Raw spectra are not sent. A multi-prediction interpretation was demonstrated.
- This layer does not validate the detector or make safety determinations.
  Qwen uses `reasoning_effort="none"`. GPT-OSS-120B remains an untested
  possible alternative, not the current selected model.
- Setup, usage, and limitations are documented in
  `docs/GROQ_INTERPRETATION.md`. The saved-artifact demo is
  `scripts/groq_interpretation_demo.py`.

## Important limitations and caveats

1. **Detection precision is low.** The latest test precision is 0.0677; many
   predicted gases may be false positives. Predictions must not be presented
   as confirmed detections.
2. **Latest-model robustness is unestablished.** The latest M3 checkpoint has
   not been verified across the complete 23-scenario robustness benchmark.
3. **Detection and concentration regression have different eligibility
   rules.** Presence can use known ppm or ODS labels, while regression metrics
   require usable positive ppm observations and exclude ODS-only labels.
4. **No safety validation.** The model and LLM explanation are experimental
   and must not be used for safety-critical gas detection or to establish that
   an environment is safe.
5. **Thresholds and metrics are split-specific.** Threshold selection uses
   validation only; test metrics are final evaluation, not tuning signals.
6. **Single experiment caveat.** Reported results are from saved runs; they do
   not establish multi-seed confidence intervals or statistical significance.

## Key artifacts

| Artifact | Path |
|---|---|
| M0 visual audit notebook | `notebooks/00_m0_visual_audit.ipynb` |
| M1 MAE demo and bounded benchmark | `notebooks/01_mae_smoke_test.ipynb`; `outputs/m1_benchmark/` |
| M2 full-partition best checkpoint | `outputs/m2/full_train_5epochs/best.pt` |
| M2 final and resumable checkpoints | `outputs/m2/full_train_5epochs/last.pt`; `outputs/m2/full_train_5epochs/latest.pt` |
| M2 normalizer, config, history, group IDs | `outputs/m2/full_train_5epochs/normalizer.npz`; `config.json`; `history.json`; `group_ids.npz` in the same directory |
| M2 training/reconstruction visualizations | `outputs/m2/full_train_5epochs/training_history.png`; `reconstruction_example.png` |
| M2 same-mask baseline metrics | `outputs/m2/full_train_5epochs/same_mask_baselines.json` |
| Earlier M2 10% proof | `outputs/m2/proof_10pct_span/` |
| M5-A manual analysis notebook | `notebooks/05a_latent_space_analysis.ipynb` |
| M5-A reusable analysis helpers | `scripts/latent_analysis.py` |
| M5-A saved embeddings, manifest, original summary, and plots | `outputs/m5/latent_analysis/validation_embeddings.npz`; `manifest.json`; `neighborhood_summary.json`; `umap_validation_embeddings.html`; `tsne_validation_embeddings.html` |
| M5-A generated sensitivity audit | `outputs/m5/latent_analysis/neighborhood_sensitivity.json`; `per_gas_neighborhood_analysis.csv` |
| M5-A generated versioned 15-gas plots | `outputs/m5/latent_analysis/umap_validation_embeddings_gas15.html`; `tsne_validation_embeddings_gas15.html` |
| M5-A methods, results, caveats, and handoff | `docs/M5A_LATENT_ANALYSIS.md` |
| M5-B generated interactive report | `reports/final_interactive_report.html` |
| M5-A optional dependencies | `requirements-m5.txt` |
| Latest M3 run | `outputs/m3/downstream_10pct_full_pretrain/monitor_val10pct_seed2028_5epochs/` |
| Latest M3 best checkpoint | `outputs/m3/downstream_10pct_full_pretrain/monitor_val10pct_seed2028_5epochs/pretrained_frozen/checkpoints/best.pt` |
| Latest M3 metrics and thresholds | `.../pretrained_frozen/test_metrics.json`; `validation_thresholds.json` under the latest M3 run directory |
| Latest M3 saved test predictions | `.../pretrained_frozen/test_predictions/manifest.json` and listed prediction shards |
| Historical M4 PLSR/distortion benchmark | `outputs/m5/classical_benchmark_10pct/`; summary `results_audit.md` |
| Groq setup and behavior docs | `docs/GROQ_INTERPRETATION.md` |
| Groq demo script | `scripts/groq_interpretation_demo.py` |

## Preserved implementation decisions

- Split at group level using seed 42; all three related spectra stay together.
- M2 normalizer is fitted on valid channels from the training partition only.
- Validation-selected thresholds are not fitted on test labels.
- ODS-only labels are excluded from ppm regression evaluation.
- The downstream class-support cutoff is based on training groups, not test
  frequency.
- The Groq layer receives structured predictions only, not raw spectra, and
  retains deterministic safety guidance outside the LLM.
- The final deliverable remains a self-contained interactive HTML report with
  no external-CDN dependency, as specified in `PROJECT_SPEC.md`.

## Prioritized next steps

1. **Review the M5-A per-gas outliers before making claims.** In particular,
   verify the source/group structure behind unusually high enrichment values.
   Do not call these results classification accuracy or proof of gas
   separability; the audit does not include uncertainty intervals or
   multiplicity correction.
2. **Optional model comparison.** Compare GPT-OSS-120B with the working Qwen
   integration only if useful; GPT-OSS-120B has not been tested and is not a
   blocker for the report.

## Latest verification record

- Prior full project test suite: **103/103 passed** before M5-A changes.
- M5-A focused unit tests: **18/18 passed** using Python's `unittest` runner,
  including small synthetic UMAP/t-SNE tests and sensitivity-audit coverage.
- `py_compile`, JSON/AST notebook validation, audit-cell scope checks, and
  `git diff --check`: passed.
- The saved-artifact sensitivity audit completed in the notebook and wrote its
  JSON, CSV, and manifest updates; the versioned gas15 HTML plots are present.
- The final report was regenerated from persisted artifacts. A browser check
  confirmed both latent plots initialized with all 5,000 points and working
  Plotly zoom/reset behavior, a single local Plotly.js bundle, and no
  1,686-component table.
- The report navigation and limitations/future-work section were simplified
  on request. The 23-scenario regression summary now groups MAE/RMSE within
  each model column, uses readable scenario-family labels, is filterable, and
  switches to compact metric cards on narrow screens; Section K and its
  navigation link are removed. The large all-component table remains excluded.
- The root README and report-specific README document project setup, safe
  report rebuild, notebook entry points, artifacts, and scientific caveats.
- Final report builder tests: **3/3 passed**; Python compilation and
  `git diff --check` passed. Browser checks at an 826px viewport confirmed
  all 23 scenario rows, filtering to 4 noise scenarios, responsive metric-card
  layout with no horizontal table overflow, Section K removal, and both latent
  plots rendering 5,000 points each.
- The audit used no raw spectra or model execution. Earlier notebook pipeline
  cells contain the already-generated embeddings and 2D coordinates; do not
  rerun those expensive cells just to inspect or document the sensitivity
  outputs.
