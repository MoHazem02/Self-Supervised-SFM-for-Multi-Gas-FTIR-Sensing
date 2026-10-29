# PROJECT STATE — Self-Supervised Spectral Foundation Model

> **Last updated:** 2026-10-30 | **Current Milestone:** M3 — Downstream pipeline prepared; experiments not yet run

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
| **M2** | Self-Supervised Pretraining Pipeline | ✅ 10% span proof run completed; full pretraining not run |
| **M3** | Downstream Labeled Heads & From-Scratch Baseline | 🟡 Pipeline/tests prepared; downstream training not run |
| **M4** | PLSR Baseline & Distortion Evaluation Suite | ⬜ Not started |
| **M5** | Latent Visualization & Interactive HTML Report | ⬜ Not started |
| **M6** | LLM Explainer Layer & End-to-End Smoke Test | ⬜ Not started |

- **Completed tests:** M0/M1 tests passed; after the M2-required MAE correction, 46/46 tests passed. The M3 downstream-focused tests pass 7/7; a full-suite rerun remains pending.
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
- ✅ A reduced-data span proof run was completed by the user. No pilot or full-dataset pretraining run was performed as part of this milestone.

### 10% Span Proof of Concept

- ✅ The notebook's opt-in training cell now samples 80,000 of 800,000 training groups and 10,000 of 100,000 validation groups with independent fixed seeds (`2026` and `2027`). Group-based indexing retains all three spectra per selected group; assertions verify the sample sizes, row counts, and train/validation disjointness. The selected IDs and run configuration are recorded in the proof output directory.
- ✅ Default proof configuration: contiguous-span masking, batch size 128, and 3 epochs; fraction, seeds, batch size, epoch count, and masking strategy are configurable in the setup cell.
- ✅ Normalization is fitted from valid channels in only the selected training rows (the helper reads the indexed rows, not every spectrum) and saved alongside proof artifacts under `outputs/m2/proof_10pct_span/`. Selected group IDs, run configuration, checkpoints/history, optional plots, and same-mask baseline metrics are directed to that separate directory; pilot and earlier full-run directories are not selected or overwritten.
- ✅ The saved `best.pt` and `latest.pt` both record completed epoch 3 and best validation loss `0.2127010519`. Training losses by epoch were `[0.4423299, 0.2709718, 0.2354607]`; validation losses were `[0.2837417, 0.2372304, 0.2127011]`.
- ✅ At epoch 3, raw-transmittance masked-valid validation MSE was `0.00172946` and masked-channel cosine similarity was `0.89194`. Same-mask raw-MSE comparison was MAE `0.00188713`, same-sample mean `0.00822287`, training-set mean `0.00708473`, and linear interpolation `0.00862314`.
- ✅ The checkpoint is `outputs/m2/proof_10pct_span/best.pt`; its matching training-only normalizer is `outputs/m2/proof_10pct_span/normalizer.npz`. The checkpoint confirms span masking, completed epoch 3, and model dimensions (257 channels, 128 embedding, 4 encoder layers); the adjacent `config.json` confirms batch size 128 and 3 configured epochs. The normalizer contains 257-channel mean and standard-deviation vectors.
- ⚠️ This result is an encouraging proof of concept, not evidence of full-data convergence, final generalization, or a downstream gas-identification benefit. It used 80,000 training groups and 10,000 validation groups (10% of each split), and only three epochs. The recorded validation metrics use a 10% group subset. No test split was used for this M2 result.

---

## M3 Downstream Pipeline Preparation

- ✅ Added `scripts/downstream_pipeline.py` and `notebooks/03_downstream_gas_identification.ipynb`. The notebook verifies and loads the actual M2 span checkpoint and its matching normalizer; it fails clearly if required files or CUDA are unavailable.
- ✅ The planned group split is 80/10/10 with seed 42. Eligible training groups have labels on all three spectra; ppm and ODS entries both provide valid presence labels. This intentionally uses ODS-containing groups for presence training, consistent with the task's label-specific requirement, rather than the stricter all-ppm-only sample rule in the original spec. The 10% labeled sample is selected from sorted eligible training group IDs without replacement using `numpy.random.default_rng(42)` and `floor(0.10 * eligible_group_count)`. Selected IDs and the rule are saved.
- ✅ Regression targets are log10(ppm), formed only from finite positive ppm entries whose ODS entry is NaN. ODS-only entries are never used as concentration targets. Regression loss is masked per row and gas; the presence loss can use ODS-containing labels.
- ✅ The pretrained encoder is loaded strictly from `best.pt` and frozen in evaluation mode. The scratch baseline uses the same encoder architecture and downstream heads with fresh random initialization and a trainable encoder; no pretrained encoder tensors are loaded into it. Both use identical sampled training groups, validation data, fixed training configuration, validation threshold selection, and evaluation code.
- ✅ Aggregate detection metrics include only classes with at least 20 distinct positive selected training groups. Regression aggregation uses the same minimum support in distinct ppm-labeled training groups. Excluded classes and support counts are persisted; validation/test support does not determine inclusion. Per-gas precision/recall/F1, macro/micro F1, ppm MAE, and R² when support and target variance permit are saved with sample/label-eligibility counts.
- ✅ Per-gas thresholds are selected on validation data only. Test datasets are constructed in the final evaluation cell after both model variants have trained and their thresholds have been selected.
- ✅ Metrics are accumulated online; validation thresholds are calibrated batchwise, and test predictions are written as bounded compressed shards with a manifest to avoid materializing large all-gas probability matrices in memory. Configs, checkpoints, group manifests, per-gas metrics, and up to five grounded example explanations are saved under `outputs/m3/downstream_10pct/`. The explanation layer uses dataset component names and model estimates, states that estimates are not calibrated safety measurements, and supplies no gas-specific warnings because no verified warning source is configured.
- ⏸️ M3 training/evaluation has intentionally not been launched. The notebook defaults to `RUN_TRAINING = False`; user execution is required to produce downstream results. Therefore no claim is made that the pretrained model outperforms the scratch baseline.
- ⚠️ M3 results will inherit the limitations of the 10%/3-epoch M2 representation. The validation and test splits retain all available labeled rows, while training is restricted to the deterministic 10% eligible-group subset. A class-support floor of 20 groups is a practical filtering rule, not evidence of reliable rare-gas performance.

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
| M2 proof checkpoints/history | `outputs/m2/proof_10pct_span/` | ✅ User-run; `best.pt`, `latest.pt`, `history.json`, and matching `normalizer.npz` present |
| M3 predictions/metrics/checkpoints | `outputs/m3/downstream_10pct/` | ⏸️ Created by the user-run downstream notebook; no M3 experiment run yet |
| Report | `outputs/report/` | Empty |
| M0 Audit Report | `outputs/m0_audit/data_audit.html` | ✅ Generated |
| M0 Audit Images | `outputs/m0_audit/*.png` | ✅ Generated |
| M1 Demo Plots | `outputs/m1/*.png` | ✅ Generated |
| M1 Benchmark | `outputs/m1_benchmark/` | ✅ Bounded results, metrics, and visualizations available |
| M2 Pipeline | `notebooks/02_self_supervised_pretraining.ipynb` | ✅ 10% span proof completed; full training not run |
| M3 Downstream Pipeline | `notebooks/03_downstream_gas_identification.ipynb` | ✅ Prepared; training intentionally left to user |

## Unresolved Decisions

1. **Representation:** M2 pretraining and the M3 input use the established normalized transmittance representation; absorbance comparisons remain deferred to M4.
2. **Output classes:** M3 uses the verified 5,336-component metadata universe filtered by a training-only minimum support of 20 distinct groups. Test-set frequency is never used for class selection.
3. **Patch size:** P=1 (channel-level) is implemented and loaded from the M2 checkpoint.
4. **Regression formulation:** M3 predicts log10 ppm for supported gases and masks non-ppm entries; evaluation reports ppm MAE and R² where supported.
5. **LLM provider:** The M3 explainer is deterministic and grounded in component metadata/model outputs; no LLM provider or safety-warning source is configured.
6. **HITRAN/HAPI integration:** Deferred until core pipeline validation.

## Known Issues/Bugs

- Pylance currently reports a global Python interpreter in this workspace; select the existing `dlclass` Conda kernel in VS Code before running notebook cells. The CUDA check fails explicitly if the selected environment cannot access CUDA.

## Next Milestone

Run `notebooks/03_downstream_gas_identification.ipynb` manually in the `dlclass` kernel to train and compare the pretrained-frozen and from-scratch models. Inspect its validation-selected thresholds and test metrics before proceeding to M4 (PLSR and distortion evaluation). HAPI and the final HTML report remain deferred.
