# PROJECT STATE — Self-Supervised Spectral Foundation Model

> **Last updated:** 2026-10-28 | **Current Milestone:** M0 — Environment & Data Loading (completed)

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
| **M1** | Normalizer & 1D MAE Backbone | ⬜ Not started |
| **M2** | Self-Supervised Pretraining Pipeline | ⬜ Not started |
| **M3** | Downstream Labeled Heads & From-Scratch Baseline | ⬜ Not started |
| **M4** | PLSR Baseline & Distortion Evaluation Suite | ⬜ Not started |
| **M5** | Latent Visualization & Interactive HTML Report | ⬜ Not started |
| **M6** | LLM Explainer Layer & End-to-End Smoke Test | ⬜ Not started |

- **Completed tests:** All M0 tests passed (see below)
- **Blockers:** None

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

## Commands Executed

```bash
# Implemented and tested
python -m pytest tests/test_dataset.py -v
python -m pytest tests/test_split.py -v

# Manual verification commands
python -c "from src.data.split import create_group_split; from pathlib import Path; splits = create_group_split(Path('Internship_Spectra_3M/data'), seed=42); print('Split sizes:', {k: len(v) for k, v in splits.items()})"
python -c "from src.data.split import sample_labeled_subset; labeled = sample_labeled_subset(splits['train'], 0.1, seed=42); print('Labeled subset size:', len(labeled))"
python -c "from src.data.dataset import SpectraDataset; from pathlib import Path; file_paths = [Path('Internship_Spectra_3M/data/spectra_0000.h5')]; dataset = SpectraDataset(file_paths, splits['train']); print('Dataset length:', len(dataset))"

# Visual audit commands
jupyter notebook notebooks/00_m0_visual_audit.ipynb  # To view audit notebook
python scripts/run_m0_audit.py  # To regenerate audit report
```

## Output Paths

| Artifact | Path | Status |
|---|---|---|
| Checkpoints | `outputs/checkpoints/` | Empty |
| Predictions | `outputs/predictions/` | Empty |
| Metrics | `outputs/metrics/` | Empty |
| Report | `outputs/report/` | Empty |
| M0 Audit Report | `outputs/m0_audit/data_audit.html` | ✅ Generated |
| M0 Audit Images | `outputs/m0_audit/*.png` | ✅ Generated |

## Unresolved Decisions

1. **Representation:** Transmittance (raw) vs. absorbance (−log T) — test both, decide after M1
2. **Output classes:** Full 5,336 vs. top-K most frequent — decide after inspecting test-set frequency
3. **Patch size:** P=1 (channel-level) vs. P=4–8 (patch-level) — test after M1
4. **Regression formulation:** Predict all 5,336 concentrations vs. only detected gases — decide at M3
5. **LLM provider:** Which API for explanation layer — decide at M6
6. **HITRAN/HAPI integration:** Deferred until core pipeline validated

## Known Issues/Bugs

None. M0 implementation completed successfully with all tests passing.
