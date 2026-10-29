# PROJECT STATE — Self-Supervised Spectral Foundation Model

> **Last updated:** 2026-10-29 | **Current Milestone:** M2 — Pretraining pipeline prepared; no training run

---

## Dataset Schema

| Property | Value |
|---|---|
| Total spectra | 3,000,000 in 100 HDF5 files (30k rows/file) |
| Channels | 257: 2083.33 – 7142.70 cm⁻¹, step ~19.76 cm⁻¹, ascending |
| Value range | Transmittance-like, centered ~1.0, range [0, ~1.2] |
| Valid mask | ~76% valid on avg; invalid = placeholder 1.0; ~60 unique patterns; masking concentrated >6400 cm⁻¹ |
| Components | 5,336 in `components.json`; ~4,632 appear in data; 5,228 have CAS numbers |
| Components/row | 0–22, mean ~4.65; 0.7% have zero components |
| Labels | Variable-length via `component_offsets`/`component_ids`/`component_ppm`/`optical_depth_scale` |
| ppm/ods | Mutually exclusive (0 violations); ~83% rows usable (all ppm); 17% have ≥1 ods entry |
| ppm range | [0.001, 100000]; median ~99; 95th pct ~6034 |
| Groups | 1,000,000 groups × 3 rows; disjoint across files; same composition, different noise/mask |
| Intra/inter MSE | ~0.0003 / ~0.019 (65× ratio) |
| Pre-defined split | None |

## Approved Architecture

> [!IMPORTANT]
> **STATUS: PROPOSED** — pending user review.

- **Masked Spectral Autoencoder** with 1D Transformer encoder
  - Encoder: 4 layers, 4 heads, `embed_dim=128`, `ffn_dim=512`, dropout=0.1, `patch_size=1`
  - Masking: 25% of valid channels
  - Decoder: 1 layer, `dim=64`
  - Target params: <5M
- **Downstream:** frozen encoder + MLP heads (detection: multi-label BCE; regression: MSE)
- **Classical baseline:** PLSR (scikit-learn)
- **From-scratch baseline:** same architecture, no pretraining
- **Split:** 80/10/10 by `group_id`, `seed=42`
- **Labeled fraction:** 10% of usable training rows

## Milestone Tracker

| Milestone | Description | Status |
|---|---|---|
| **M0** | Environment & Data Loading | ✅ Completed |
| **M1** | Normalizer & 1D MAE Backbone | ✅ Completed |
| **M2** | Self-Supervised Pretraining Pipeline | 🟡 Pipeline prepared; smoke, pilot, and full training not run |
| **M3** | Downstream Labeled Heads & From-Scratch Baseline | ⬜ Not started |
| **M4** | PLSR Baseline & Distortion Evaluation Suite | ⬜ Not started |
| **M5** | Latent Visualization & Interactive HTML Report | ⬜ Not started |
| **M6** | LLM Explainer Layer & End-to-End Smoke Test | ⬜ Not started |

- **Completed tests:** M0/M1 tests passed; the current full suite passes 46/46 after the M2-required MAE correction.
- **Blockers:** None known. The VS Code notebook kernel must be explicitly selected as the existing `dlclass` Conda environment.

## M0 Test Results

All unit tests for M0 passed successfully:

### Dataset Tests
- ✅ `test_dataset_loads_single_file` - Dataset loads first HDF5 file and returns correct structure
- ✅ `test_spectrum_shape_and_dtype` - Spectrum tensors have correct shape (257,) and dtype (float32)
- ✅ `test_invalid_channels_zeroed` - Invalid channels (valid_mask=False) are correctly zeroed
- ✅ `test_valid_mask_boolean` - Valid mask is properly boolean typed
- ✅ `test_component_tensors` - Component IDs and concentrations have correct dtypes and lengths
- ✅ `test_collate_fn` - Custom collate function works correctly for batching
- ✅ `test_ods_handling` - ODS entries are correctly identified and marked as non-usable
- ✅ `test_label_decoding` - Labels are correctly decoded from variable-length arrays

### Split Tests
- ✅ `test_create_group_split_disjoint` - Train/val/test splits are mutually exclusive
- ✅ `test_create_group_split_exhaustive` - All groups are assigned to exactly one split
- ✅ `test_create_group_split_deterministic` - Splitting is reproducible with same seed
- ✅ `test_create_group_split_ratio` - Splits maintain correct 80/10/10 proportions
- ✅ `test_sample_labeled_subset_size` - Labeled subset sampling returns correct size (~10% of training groups)
- ✅ `test_sample_labeled_subset_deterministic` - Sampling is reproducible with same seed

### Manual Verification
- ✅ Dataset loading and indexing works correctly for all partitions
- ✅ Group-level filtering maintains all 3 rows of each group together
- ✅ Labeled subset contains correct number of groups (80,000)
- ✅ ODS handling correctly identifies non-usable rows
- ✅ Invalid channels are properly zeroed in spectra

### Visual Audit Results (from notebooks/00_m0_visual_audit.ipynb)
- ✅ Single spectrum visualization shows proper handling of valid/invalid channels
- ✅ Validity-mask heatmap confirms systematic masking pattern at high wavenumbers
- ✅ Three related spectra from same group show expected variations
- ✅ Gas-label summary shows correct component distribution and PPM/ODS ratios
- ✅ Split verification confirms 80/10/10 proportions with no overlaps
- ✅ Loader correctness checks confirm all data structures are properly handled

## M1 Implementation Results

All unit tests for M1 passed successfully:

### Preprocessing Tests
- ✅ `test_transmittance_to_absorbance_basic` - Basic transmittance to absorbance conversion works
- ✅ `test_transmittance_to_absorbance_clipping` - Clipping of non-positive values works correctly
- ✅ `test_transmittance_to_absorbance_invalid_channels` - Invalid channels handled properly
- ✅ `test_normalizer_initialization` - Normalizer initializes correctly
- ✅ `test_normalizer_fit_and_transform` - Fitting and transforming works
- ✅ `test_normalizer_save_load` - Saving and loading works correctly

### Encoder Tests
- ✅ `test_encoder_initialization` - Encoder initializes with correct parameters
- ✅ `test_encoder_parameter_count` - Encoder has reasonable parameter count (<5M)
- ✅ `test_encoder_forward_single_sample` - Forward pass with single sample works
- ✅ `test_encoder_forward_batch` - Forward pass with batch works
- ✅ `test_encoder_with_invalid_channels` - Invalid channels handled properly
- ✅ `test_encoder_pool_single_sample` - Pooling with single sample works
- ✅ `test_encoder_pool_batch` - Pooling with batch works
- ✅ `test_encoder_pool_partial_valid` - Pooling with partially valid channels works
- ✅ `test_encoder_different_patch_sizes` - Different patch sizes work
- ✅ `test_encoder_gradient_flow` - Gradients flow through encoder

### MAE Tests (15 passed at M1 completion)
- ✅ `test_mae_initialization` - MAE initializes correctly
- ✅ `test_mae_parameter_count` - MAE has reasonable parameter count
- ✅ `test_mae_forward_single_sample` - Forward pass with single sample works
- ✅ `test_mae_forward_batch` - Forward pass with batch works
- ✅ `test_mae_masking_behavior` - Masking never selects invalid positions
- ✅ `test_mae_loss_finiteness` - Loss is finite for samples with few valid channels
- ✅ `test_mae_gradient_flow` - Gradients flow through MAE
- ✅ `test_mae_cpu_execution` - Works on CPU
- ✅ `test_mae_overfit_smoke_test` - Basic optimization works
- ✅ `test_mae_get_encoder` - Can extract pretrained encoder
- ✅ `test_mae_reproducible_masking` - Produces finite outputs consistently
- ✅ `test_mae_loss_calculation_and_independent_agreement` - `output['loss']` matches manual masked-valid MSE within 1e-6
- ✅ `test_mae_cosine_similarity_safe_and_masked_positions` - Numerically safe cosine similarity with eps=1e-8
- ✅ `test_mae_masked_positions_have_positional_variation` - Reconstructed tokens have position-dependent variation

> The user-reported pre-M2 results were 15/15 MAE tests and 45/45 project tests. M2 validation after the targeted masking/context correction is 16/16 MAE tests and 46/46 total tests.

## M2 Pretraining Pipeline Preparation

- ✅ Added `notebooks/02_self_supervised_pretraining.ipynb` with environment/CUDA checks, bounded group-separated data loading, training-only normalization, configurable random/span masking, an opt-in one-batch CUDA smoke test, a separately opt-in pilot, a separately guarded full-pretraining cell, validation plots, and same-mask baseline evaluation.
- ✅ Added `scripts/pretrain_pipeline.py` for HDF5 row indexing, locality-aware shuffled batches, process-local HDF5 handles, valid-only train statistics, validation, checkpointing, and resume support.
- ✅ Validation tracks normalized masked reconstruction loss, raw-transmittance validation MSE, and masked-channel cosine similarity. `latest.pt`, `best.pt`, and `history.json` are written per completed epoch; checkpoint state includes optimizer/scaler/history for resumption.
- ✅ Random-point and contiguous-span strategies remain selectable through the existing MAE API. Same-sample mean, training-set mean, and linear-interpolation baselines are evaluated against the exact masked-valid positions used for that MAE pass.
- ✅ The historical bounded benchmark in `outputs/m1_benchmark/validation_metrics.json` is displayed with a warning that its sample/mask selection differs; it is not misrepresented as a direct head-to-head result.
- ✅ Fixed a verified M1 blocker required for meaningful pretraining: masked targets had been passed into the encoder, and the pointwise decoder could not use visible spectral context. The encoder now receives zeroed masked values, and the decoder uses the specified lightweight Transformer context. Added `test_mae_reconstruction_uses_visible_context_without_target_leakage`.
- ✅ Verified the existing Conda environment directly: Python 3.10, PyTorch 2.5.1+cu121, CUDA available, NVIDIA GeForce RTX 4060 Ti.
- ✅ Validation: 16/16 MAE tests, 46/46 total project tests, notebook JSON and all Python cells parsed, helper file syntax checked, and HDF5 indexing/normalization/batching checked on synthetic data.
- ⏸️ No smoke-training cell, pilot, full-dataset statistics scan, or full pretraining was executed. No dependencies were installed.

### 10% Span Proof of Concept

- ✅ The notebook's opt-in training cell now samples 80,000 of 800,000 training groups and 10,000 of 100,000 validation groups with independent fixed seeds (`2026` and `2027`). Group-based indexing retains all three spectra per selected group; assertions verify the sample sizes, row counts, and train/validation disjointness. The selected IDs and run configuration are recorded in the proof output directory.
- ✅ Default proof configuration: contiguous-span masking, batch size 128, and 3 epochs; fraction, seeds, batch size, epoch count, and masking strategy are configurable in the setup cell.
- ✅ Normalization is fitted from valid channels in only the selected training rows (the helper reads the indexed rows, not every spectrum) and saved alongside proof artifacts under `outputs/m2/proof_10pct_span/`. Selected group IDs, run configuration, checkpoints/history, optional plots, and same-mask baseline metrics are directed to that separate directory; pilot and earlier full-run directories are not selected or overwritten.
- ⚠️ This reduced-data run is a proof of concept only: its limited training groups and three epochs do not establish full-data convergence, final model quality, or representative performance. Validation remains group-disjoint but is likewise a 10% subset.
- ⏸️ The proof-of-concept cell has not been run as part of this update.

---

## Metric Pipeline Audit & Baseline Investigation

### Audit Findings
1. **Target Representation in Previous Smoke Test**:
   - The reported 20-step smoke test evaluated on unnormalized raw transmittance.
   - Raw FTIR transmittance spectra have a flat baseline centered near ~0.98 with very low variance ($\sigma^2 \approx 0.0028$).
   - A same-sample mean baseline predicting the mean of unmasked channels achieves a trivial MSE of ~0.0025.
   - An untrained neural network outputs uncalibrated values near 0, giving an initial MSE of ~0.31. In 20 steps, the MAE reduced MSE from 0.313 to 0.050 (84% drop), but was still in early baseline-learning phase.
2. **Normalized vs Raw Transmittance Benchmark**:
   - When trained on per-channel z-normalized data (fitted strictly on training set) and mapped back to raw transmittance space, a 20-step model achieves raw MSE of 0.003274 (compared to same-sample mean baseline 0.002561, ratio 0.78x).
3. **Deterministic Benchmark Results (50 held-out validation samples, identical masks)**:
   - **Target range**: [0.172, 1.047], mean = 0.9841, std = 0.0526
   - **Linear Interpolation Baseline**: MSE = 0.000204 (RMSE: 0.0143)
   - **Same-Sample Mean Baseline**: MSE = 0.002561 (RMSE: 0.0506)
   - **Training-Set Mean Baseline**: MSE = 0.003033 (RMSE: 0.0551)
   - **MAE (20 steps, normalized-space training & denorm eval)**: MSE = 0.003274 (RMSE: 0.0572)
   - **MAE (20 steps, raw-space training)**: MSE = 0.048959 (RMSE: 0.2213)

### Verified Root Causes
1. **Model Positional Encoding Bug (Fixed)**: Positional encoding was previously missing from mask tokens, preventing spatial differentiation of masked channels. Fixed and verified via regression tests.
2. **Training Regimes**: Raw transmittance space creates a severe scale imbalance where standard initialization places predictions far from the 1.0 baseline. Training in normalized space eliminates this bias and achieves comparable loss to the mean baseline in only 20 steps.
3. **Baseline Strength**: Because spectral channels are continuous and mostly flat, linear interpolation and same-sample mean are exceptionally strong heuristic baselines. A 20-step smoke test is insufficient to learn fine molecular absorption signatures; multi-epoch pretraining across diverse mixtures is required.

## Commands Executed

```bash
# M0 tests
python -m pytest tests/test_dataset.py -v
python -m pytest tests/test_split.py -v

# M1 tests
python -m pytest tests/test_preprocessing.py -v
python -m pytest tests/test_encoder.py -v
python -m pytest tests/test_mae.py -v

# Manual verification commands
python -c "from src.data.split import create_group_split; from pathlib import Path; splits = create_group_split(Path('Internship_Spectra_3M/data'), seed=42); print('Split sizes:', {k: len(v) for k, v in splits.items()})"
python -c "from src.data.split import sample_labeled_subset; labeled = sample_labeled_subset(splits['train'], 0.1, seed=42); print('Labeled subset size:', len(labeled))"
python -c "from src.data.dataset import SpectraDataset; from pathlib import Path; file_paths = [Path('Internship_Spectra_3M/data/spectra_0000.h5')]; dataset = SpectraDataset(file_paths, splits['train']); print('Dataset length:', len(dataset))"

# Visual audit commands
jupyter notebook notebooks/00_m0_visual_audit.ipynb  # To view audit notebook
python scripts/run_m0_audit.py  # To regenerate audit report

# M1 demonstration commands
jupyter notebook notebooks/01_mae_smoke_test.ipynb  # To view MAE demonstration
python scripts/mae_demo.py  # To run MAE demonstration and generate plots
python scripts/baseline_comparison.py  # To compare MAE with simple baseline
```

## Output Paths

| Artifact | Path | Status |
|---|---|---|
| Checkpoints | `outputs/m2/` | Not generated; smoke/pilot/full training not run |
| Predictions | `outputs/predictions/` | Empty |
| Metrics | `outputs/metrics/` | Empty |
| Report | `outputs/report/` | Empty |
| M0 Audit Report | `outputs/m0_audit/data_audit.html` | ✅ Generated |
| M0 Audit Images | `outputs/m0_audit/*.png` | ✅ Generated |
| M1 Demo Plots | `outputs/m1/*.png` | ✅ Generated |
| M1 Benchmark | `outputs/m1_benchmark/` | ✅ Bounded results, metrics, and visualizations available |
| M2 Pipeline | `notebooks/02_self_supervised_pretraining.ipynb` | ✅ Prepared; execution intentionally left to user |

## Unresolved Decisions

1. **Representation:** Transmittance (raw) vs. absorbance (−log T) — both supported, will compare during validation
2. **Output classes:** Full 5,336 vs. top-K most frequent — decide after inspecting test-set frequency
3. **Patch size:** P=1 (channel-level) vs. P=4–8 (patch-level) — test after M1
4. **Regression formulation:** Predict all 5,336 concentrations vs. only detected gases — decide at M3
5. **LLM provider:** Which API for explanation layer — decide at M6
6. **HITRAN/HAPI integration:** Deferred until core pipeline validated

## Known Issues/Bugs

- Pylance currently reports a global Python interpreter in this workspace; select the existing `dlclass` Conda kernel in VS Code before running notebook cells. The CUDA check fails explicitly if the selected environment cannot access CUDA.

## Next Milestone

M2 is prepared but not trained. Run the notebook manually as documented before proceeding to M3.
