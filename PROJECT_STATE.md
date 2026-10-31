# PROJECT STATE — Self-Supervised Spectral Foundation Model

> **Last updated:** 2026-10-31 | **Current Milestone:** M6 — Groq interpretation layer implemented; real API demonstration remains manual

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
| **M2** | Self-Supervised Pretraining Pipeline | ✅ 10% span proof run completed; full-partition 5-epoch run prepared, not started |
| **M3** | Downstream Labeled Heads & From-Scratch Baseline | 🟡 Pipeline/tests prepared; downstream training not run |
| **M4** | PLSR Baseline & Distortion Evaluation Suite | ⬜ Not started |
| **M5** | Latent Visualization & Interactive HTML Report | ⬜ Not started |
| **M6** | LLM Explainer Layer & End-to-End Smoke Test | 🟡 Groq integration and mocked tests ready; live request not run |

- **Completed tests:** M0/M1 tests passed; after the M2-required MAE correction, 46/46 tests passed. Current focused checks: M3 downstream pipeline 12/12 and Groq mocked integration 12/12; a full-suite rerun remains pending.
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
- ✅ Validation tracks normalized masked reconstruction loss, raw-transmittance validation MSE, and masked-channel cosine similarity. `latest.pt`, `last.pt`, `best.pt`, and `history.json` are written per completed epoch; checkpoint state includes optimizer/scaler/history for resumption.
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

### Full-partition 5-epoch experiment preparation (not run)

- ✅ Updated the existing M2 notebook to prepare a fresh run over all 800,000 seed-42 training groups (approximately 2,400,000 spectra) for 5 epochs. The completed proof experiment and its artifacts remain unchanged.
- ✅ The full-training cell uses the exact fixed 10,000-group validation sample saved by the proof run manifest, span masking at 25%, batch size 128, the existing MAE architecture, and existing AdamW/training settings. It fits a new normalizer from only the full training dataset's indexed valid channels.
- ✅ Before training, the cell verifies full train group selection, exact train/validation group IDs, disjoint train/validation/test splits, and exactly three indexed spectra per selected group. Test groups are never included in dataset selection or normalization.
- ✅ The full output path is isolated at `outputs/m2/full_train_5epochs/`; the cell refuses to run if it already exists and always uses `resume_from=None`. Expected training artifacts are `best.pt` (lowest validation loss), `last.pt` (final completed epoch), `latest.pt` (resume point), `history.json`, `normalizer.npz`, `config.json`, and `group_ids.npz`. Post-run notebook cells save reconstruction plots and same-mask baseline metrics in that directory.
- ⏸️ The full run has not been started. To run manually in VS Code with the `dlclass` kernel: run the code cells titled **Setup/configuration**, **CUDA verification**, **Group split and bounded datasets**, and **Model/loaders**. Set `RUN_FULL_PRETRAINING = True` in **Setup/configuration** and rerun it, then execute **FULL TRAIN — 100% TRAIN PARTITION, 5 EPOCHS** (notebook cell 12). Run the final plotting and baseline cells after it completes. Do not use Run All.
- ⚠️ Resource note: full training exposes 12 million spectra to the optimizer across 5 epochs, plus a 2.4-million-row training-only statistics pass. Dataset indexing retains per-row file/row indices and uses block-shuffled loading (`num_workers=0`); this avoids materializing all spectra in RAM, but substantial I/O and GPU runtime are expected. The training code prints train and validation loss after each epoch.

---

## M3 Downstream Pipeline Preparation

- ✅ Added `scripts/downstream_pipeline.py` and `notebooks/03_downstream_gas_identification.ipynb`. The notebook verifies and loads the actual M2 span checkpoint and its matching normalizer; it fails clearly if required files or CUDA are unavailable.
- ✅ The planned group split is 80/10/10 with seed 42. Eligible training groups have labels on all three spectra; ppm and ODS entries both provide valid presence labels. This intentionally uses ODS-containing groups for presence training, consistent with the task's label-specific requirement, rather than the stricter all-ppm-only sample rule in the original spec. The 10% labeled sample is selected from sorted eligible training group IDs without replacement using `numpy.random.default_rng(42)` and `floor(0.10 * eligible_group_count)`. Selected IDs and the rule are saved.
- ✅ Regression targets are log10(ppm), formed only from finite positive ppm entries whose ODS entry is NaN. ODS-only entries are never used as concentration targets. Regression loss is masked per row and gas; the presence loss can use ODS-containing labels.
- ✅ The pretrained encoder is loaded strictly from `best.pt` and frozen in evaluation mode. The scratch baseline uses the same encoder architecture and downstream heads with fresh random initialization and a trainable encoder; no pretrained encoder tensors are loaded into it. Both use identical sampled training groups, validation data, fixed training configuration, validation threshold selection, and evaluation code.
- ✅ Aggregate detection metrics include only classes with at least 20 distinct positive selected training groups. Regression aggregation uses the same minimum support in distinct ppm-labeled training groups. Excluded classes and support counts are persisted; validation/test support does not determine inclusion. Per-gas precision/recall/F1, macro/micro F1, ppm MAE, and R² when support and target variance permit are saved with sample/label-eligibility counts.
- ✅ Per-gas thresholds are selected on validation data only. Test datasets are constructed in the final evaluation cell after both model variants have trained and their thresholds have been selected.
- ✅ Metrics are accumulated online; validation thresholds are calibrated batchwise, and test predictions are written as bounded compressed shards with a manifest to avoid materializing large all-gas probability matrices in memory. Configs, checkpoints, group manifests, per-gas metrics, and up to five example explanations are saved under `outputs/m3/downstream_10pct/`. `explain_prediction()` remains the deterministic formatter and fallback; the opt-in M6 Groq layer consumes its already-thresholded predictions and adds structured interpretation without changing inference values.
- ✅ Routine epoch validation, early stopping, and checkpoint selection now use a deterministic sample of 10% of validation groups: 10,000 of 100,000 groups, selected from sorted validation IDs without replacement using `numpy.random.default_rng(2028)`. Rows remain grouped; the full validation dataset is retained separately for final threshold selection and diagnostics. The monitoring IDs and configuration are saved under the run-specific `outputs/m3/downstream_10pct/monitor_val10pct_seed2028/` directory. The fixed 79,521-group (238,563-row) labeled training sample and the 80/10/10 group split are unchanged.
- ✅ The existing support report was verified: 108 detection classes and 108 ppm-regression classes meet the unchanged threshold of 20 distinct training groups; 5,228 classes are excluded for each task. Detection support counts distinct selected training groups with known presence, while regression support counts distinct groups with finite positive ppm and no ODS label. Both supported-class counts range from 2,265 to 37,131 groups.
- ✅ Training and monitoring-validation datasets are closed only after both model variants finish; the separate full validation dataset remains open for threshold calibration. Existing checkpoints and results are protected: new training is isolated to the run-specific directory, and deterministic JSON results may only be re-saved when identical.
- ✅ The user completed both three-epoch variants in `outputs/m3/downstream_10pct/monitor_val10pct_seed2028_3epochs/`; this audit did not retrain either model or alter predictions/checkpoints. Test evaluation contains 298,179 labeled rows. Macro/micro detection F1 was 0.0742/0.2349 for the frozen-pretrained model and 0.1495/0.2073 for the from-scratch model. These results do not show a consistent pretrained-model advantage.
- ⚠️ M3 results will inherit the limitations of the 10%/3-epoch M2 representation. The validation and test splits retain all available labeled rows, while training is restricted to the deterministic 10% eligible-group subset. A class-support floor of 20 groups is a practical filtering rule, not evidence of reliable rare-gas performance.
- **Manual notebook execution (`notebooks/03_downstream_gas_identification.ipynb`):** select the existing `dlclass` kernel; run cells 1–5 in order to verify CUDA/artifacts, reuse the labeled training manifest, create/save the deterministic monitoring-validation group manifest, construct both validation datasets, and initialize the models. To train, run cell 6 explicitly; it trains both variants with the sampled monitoring dataset. Then run cell 7 for thresholds using full validation, cell 8 for test evaluation and prediction artifacts, and cell 9 for explanations. Do not run cells 6–9 unless you intend to launch those experiments.

### Completed M3 results audit

- ✅ Read-only audit outputs are saved under `outputs/m3/diagnostics/`: `m3_detection_threshold_test_metrics.csv` (108 gases × both models, including validation thresholds, test support, predicted-positive counts, TP/FP/FN, precision, recall and F1), `m3_concentration_test_metrics_ppm.csv` (per-gas ppm MAE/RMSE/R² and row/group support), `m3_training_support_independent.csv` (independently recomputed support for all 5,336 component IDs), `m3_explanation_threshold_checks.csv`, and `m3_audit_summary.md` / `.json`.
- ✅ Thresholds came from the full 100,000-group validation split only. Frozen-pretrained thresholds range 0.05–0.45 (105/108 at 0.05); scratch thresholds range 0.05–0.40 (85/108 at 0.05). The lowest-threshold detections in saved examples are consistent with their thresholds: the five scratch example detections had probabilities about 0.0503–0.0635 against a 0.05 threshold. All five saved explanation rows per model were matched to their prediction-shard rows. Persisted probabilities are float16, so a small number of rounded probabilities can compare differently from the separately stored thresholded bit; the audit confusion counts use that stored prediction bit.
- ✅ Independent decoding of labels for the saved 79,521 training groups exactly reproduced both saved support counts for all 5,336 component IDs. The 108 supported detection and ppm-regression classes have identical per-gas support (2,265–37,131 groups). This equality is data-specific: for each supported gas, groups containing ODS labels are already included in that gas's usable-ppm group set, so ODS adds no distinct group to its detection support. ODS-only group contributions do occur for rare classes, but none meet the unchanged 20-group support floor.
- ⚠️ The project specification requires `log10(ppm + 1)` with inverse `10**prediction - 1`. Source inspection confirms the actual trained targets use `log10(ppm)` and both test metrics and `explain_prediction()` invert with `10**prediction` (clipped to the observed ppm range). The formatter therefore matches the existing checkpoints; changing only its inverse would make explanations inconsistent with trained outputs. The spec/implementation mismatch remains open for a future model-pipeline correction.
- ⚠️ RMSE in the diagnostic table is recomputed from persisted float16 log-prediction shards; MAE and R² from the original test evaluation are retained alongside shard-recomputed values to expose the small storage-precision difference. No threshold, split, prediction, or checkpoint was changed during this audit.

---

## M5 — Classical Benchmarking Preparation

- ✅ Added `scripts/plsr_benchmark.py` and `notebooks/04_classical_benchmarking.ipynb`. The notebook reloads the same seed-42 80/10/10 group partition, exact 79,521-group/238,563-row M3 labeled training subset, and saved 108 detection/108 ppm-regression classes. It verifies the completed M3 checkpoints/test row count and requires the `dlclass` CUDA environment for neural inference.
- ✅ PLSR trains a multi-output presence model using labeled rows (including ODS presence labels) and a multi-output concentration model using only training rows with no ODS entries. Ppm-usable absent gases are represented as zero concentration; observed positive ppm targets use the spec-aligned `log10(ppm + 1)` transform. PLSR component counts are selected on validation only (macro detection F1 and mean per-gas log-ppm RMSE), then both transmittance and absorbance models are fit. This compact multi-output approach keeps the 108 supported classes in scope rather than fitting hundreds of independent models.
- ✅ Preprocessing imputes invalid channels using means computed from valid channels in the selected training subset only. Neural thresholds are recalibrated from full validation for M5 with a shared expanded 48-candidate probability grid from 0.0001 through 0.9999; the previous M3 grid began at 0.05, and most stored thresholds sat at that lower search boundary. Reports flag selections at either search boundary and score the operational float32 thresholds. PLS score thresholds are also selected from validation only, with their validation scores matching the stored thresholds.
- ✅ Robustness evaluation is prepared for identical batchwise raw-transmittance inputs across the two saved neural models and the PLS transmittance/absorbance models: clean test spectra; additive Gaussian noise at SNR 500/1000/2000/3000; polynomial baseline drift for degrees 1/2/3 crossed with amplitudes 0.01/0.03/0.05; signed cubic-interpolated channel shifts of +/-1/2/3; and random channel dropout of 5%/10%/20%. Test labels are used only for final metrics; no train/validation distortions are introduced.
- ✅ PLS concentration training and model selection exclude training rows containing any ODS label. Per-gas effective PLS ppm support counts distinct groups with usable ppm labels remaining after that exclusion. A training-only floor of 20 such groups selects the common aggregate regression class set; the same set is used for all methods, while per-gas rows for the 108 supported classes remain available. Concentration test metrics for every method use only ODS-free rows with usable ppm labels, keeping evaluation eligibility consistent.
- ✅ M5 output writes are isolated under `outputs/m5/classical_benchmark_10pct/`; when manually run, the notebook saves PLS estimators, validation selections/thresholds, a comparison summary, and per-gas metrics. Output creation is exclusive to protect prior results. No M5 result artifacts have been produced yet; existing M3 checkpoints, thresholds, predictions, and metrics are read-only.
- ⏸️ The full PLSR fitting and test/robustness experiment has not been run by the assistant. The notebook is manually executable and reports macro/micro F1, per-gas precision/recall/F1, ppm MAE/RMSE/R², and training/test support. PLSR is a baseline only; component counts are chosen on validation rather than the specification's heavier five-fold training CV. Because the neural checkpoints use `log10(ppm)` while PLSR uses the specified `log10(ppm + 1)`, this target-transform discrepancy remains explicit and all final concentration metrics are in actual ppm. The 23 planned robustness scenarios add inference and evaluation cost; no M5 fitting or test evaluation has been launched.
- **Manual notebook instructions:** in VS Code select the existing `dlclass` kernel and open `notebooks/04_classical_benchmarking.ipynb`. Run code cell 1 for environment/artifact checks; run cell 2 to rebuild the group-aware datasets, load the saved M3 checkpoints, and materialize the selected training and full validation arrays; run cell 3 to fit/tune PLSR and select neural/PLSR thresholds using validation only; finally run cell 4 for clean-test and robustness evaluation and CSV output. Cells 3–4 are the expensive experiment stages; do not use Run All unless ready to run them.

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
| M2 full-partition pretraining | `outputs/m2/full_train_5epochs/` | ⏸️ Notebook prepared for manual fresh run; no directory/artifacts created |
| M3 predictions/metrics/checkpoints | `outputs/m3/downstream_10pct/` | ⏸️ Created by the user-run downstream notebook; no M3 experiment run yet |
| Report | `outputs/report/` | Empty |
| M0 Audit Report | `outputs/m0_audit/data_audit.html` | ✅ Generated |
| M0 Audit Images | `outputs/m0_audit/*.png` | ✅ Generated |
| M1 Demo Plots | `outputs/m1/*.png` | ✅ Generated |
| M1 Benchmark | `outputs/m1_benchmark/` | ✅ Bounded results, metrics, and visualizations available |
| M2 Pipeline | `notebooks/02_self_supervised_pretraining.ipynb` | ✅ 10% span proof completed; 100%/5-epoch run prepared but not started |
| M3 Downstream Pipeline | `notebooks/03_downstream_gas_identification.ipynb` | ✅ Prepared; training intentionally left to user |

## Unresolved Decisions

1. **Representation:** M2 pretraining and the M3 input use the established normalized transmittance representation; absorbance comparisons remain deferred to M4.
2. **Output classes:** M3 uses the verified 5,336-component metadata universe filtered by a training-only minimum support of 20 distinct groups. Test-set frequency is never used for class selection.
3. **Patch size:** P=1 (channel-level) is implemented and loaded from the M2 checkpoint.
4. **Regression formulation:** M3 predicts log10 ppm for supported gases and masks non-ppm entries; evaluation reports ppm MAE and R² where supported.
5. **LLM provider:** An opt-in Groq SDK integration now interprets one already-thresholded prediction per explicit request. It uses `qwen/qwen3.8-27b` by default, strict JSON-schema output plus local validation, and a deterministic fallback; no provider call has yet been made.
6. **HITRAN/HAPI integration:** Deferred until core pipeline validation.

## M6 Groq Interpretation

- ✅ Added an optional Groq SDK client using `GROQ_API_KEY`, configurable `GROQ_MODEL` (default `qwen/qwen3.8-27b`), and `https://api.groq.com/openai/v1`. Requests use strict JSON-schema output, local response validation, a low temperature, a 20-second timeout, and no automatic retries.
- ✅ The payload is limited to already-thresholded gas predictions, validation-selected thresholds, available ppm estimates or explicit missing-estimate status, and saved detector-performance limitations. Raw spectra and test labels are not included.
- ✅ Deterministic safety notices and CO2 guidance remain outside the LLM. All predictions are labeled experimental; empty predictions do not imply safety. Invalid responses and missing credentials/provider/network conditions preserve the existing deterministic explanation.
- ✅ Added `.env.example`, `.env` ignore rules, optional dependencies, a saved-prediction demonstration script, notebook opt-in cell, and setup/safety documentation.
- ✅ Mocked tests cover CO2, mixed gases, empty predictions, missing regression estimates, schema/JSON failures, missing key, timeout, rate limit, and provider errors. No real API request has been made.
- **Manual smoke test:** Install `requirements-llm.txt` in `dlclass`, copy `.env.example` to `.env` and set `GROQ_API_KEY`, then run `python -m scripts.groq_interpretation_demo --row-index 0`. In the notebook, after prediction artifacts and validation thresholds are already available, run the final **Optional Groq interpretation** code cell with `ENABLE_GROQ_INTERPRETATION = True`. The notebook training cells are not needed when using the standalone script.

## Known Issues/Bugs

- Pylance currently reports a global Python interpreter in this workspace; select the existing `dlclass` Conda kernel in VS Code before running notebook cells. The CUDA check fails explicitly if the selected environment cannot access CUDA.
- Groq model availability and free-tier quotas are provider-controlled and may change. The optional interpretation layer is not safety-critical and does not resolve the detector's substantial false-positive limitation.

## Next Milestone

Install `requirements-llm.txt` in the existing `dlclass` environment, configure a private `.env` from `.env.example`, and manually run `python -m scripts.groq_interpretation_demo --row-index 0` to complete the live M6 smoke test. The notebook's final Groq cell is opt-in and disabled by default. HAPI simulation and the final HTML report remain deferred.
