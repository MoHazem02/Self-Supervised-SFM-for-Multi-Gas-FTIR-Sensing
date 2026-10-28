# PROJECT_SPEC — Self-Supervised Spectral Foundation Model for Multi-Gas FTIR Sensing

> **Si-Ware Systems AI & Data Science Internship — Technical Task**
> **Version:** 2.0 | **Date:** 2026-10-28 | **Status:** APPROVED FOR IMPLEMENTATION

---

## 1. Acceptance Criteria

Every graded step is mapped to quantitative, verifiable pass/fail conditions.

| Step | Weight | Criterion | Pass Condition | Fail Condition |
|------|--------|-----------|----------------|----------------|
| **1 — Conceptual Research** | 20% | Written report covering spectral representation learning, masked pretraining, cross-sensor adaptability, robustness to instrumental artifacts | All four topics addressed with cited advantages/limitations; ≥2 equivalent pages; includes mathematical formulation of Beer-Lambert law and its implications for representation choice | Fewer than 3 topics; no citations; no mathematical grounding |
| **2 — Physical Simulation** | 25% (optional bonus) | HITRAN/HAPI pipeline producing synthetic FTIR spectra | Pipeline runs end-to-end; Beer-Lambert mixtures with ILS convolution produce plausible transmittance spectra at 2000–4000 cm⁻¹; visual sanity check passes | Deferred — not blocking core deliverables |
| **3 — Self-Supervised Pretraining** | 30% | Masked Spectral Autoencoder trains on unlabeled 3M spectra | Reconstruction MSE on held-out masked channels reaches baseline level; cosine similarity ≥ 0.85 on masked valid positions; t-SNE/UMAP of encoder features shows visually separable clusters by dominant gas | Loss does not converge meaningfully; cosine similarity < 0.80; no cluster structure |
| **4 — Gas ID & Quantification** | 30% | Frozen-encoder downstream heads trained on 10% labeled data | Gas detection macro-F1 > from-scratch baseline macro-F1 (demonstrating pretraining value); concentration R² > 0 for top-20 gases; LLM explanation layer produces coherent output for ≥5 example spectra | No measurable improvement from pretraining; R² ≤ 0 for majority of evaluated gases |
| **5 — Classical Benchmarking** | 25% | PLSR baseline + fair comparison | PLSR results on identical test set; comparison table with per-gas and aggregate F1, MAE, R²; robustness curves under ≥3 distortion types; discussion of when PLSR outperforms or underperforms the foundation model | Missing PLSR; no comparative table; no robustness analysis |
| **6 — Deliverables** | — | Repo, report, reproducibility | Modular code with `requirements.txt`; `.gitignore`; self-contained interactive HTML report; all plots interactive; README with setup-to-report instructions | Missing components; non-reproducible; broken pipeline |

> **Note on thresholds:** Absolute metric thresholds (e.g., "macro-F1 ≥ 0.70") are deliberately **not** specified because this is a novel dataset with no published baselines. The core acceptance criterion is **relative improvement**: the pretrained model must measurably outperform the from-scratch baseline on the same 10% labeled data budget. The PLSR baseline provides an independent reference point.

---

## 2. Dataset Schema & Nuances

### 2.1 File Structure

| Property | Value |
|----------|-------|
| Files | 100 HDF5 (`spectra_0000.h5` – `spectra_0099.h5`) |
| Rows per file | 30,000 |
| Total spectra | **3,000,000** |
| Metadata | `manifest.json` (SHA-256 hashes), `components.json` (5,336 substances) |
| Components with CAS | 5,228 / 5,336 (108 missing CAS) |
| Components in data | ~4,632 unique IDs observed |

### 2.2 Per-File HDF5 Datasets

#### Input Signals

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `spectra` | `(30000, 257)` | `float32` | Transmittance-like signal. Mean ≈ 0.975, std ≈ 0.091, range [0.0, ~1.2]. Absorption dips go toward 0. **Placeholder 1.0** at invalid channels. |
| `wavenumbers` | `(257,)` | `float32` | 2083.33–7142.70 cm⁻¹, ascending, uniform step Δν ≈ 19.76 cm⁻¹. Identical across all rows and all files. |
| `valid_mask` | `(30000, 257)` | `uint8` | 1 = usable channel, 0 = placeholder. Mean 195.9 valid/row (~76%). Range [45, 257]. Only 0.5% of rows are fully valid. ~60 unique mask patterns per file. Masking concentrated at high-wavenumber end (>6400 cm⁻¹). |

#### Labels (Variable-Length per Row)

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `component_offsets` | `(30001,)` | `int64` | Row `i` owns slice `[offsets[i]:offsets[i+1]]` into label arrays |
| `component_ids` | `(M,)` | `int32` | Substance IDs (0-indexed); decode via `components.json`. Range [0, 5335]. |
| `component_ppm` | `(M,)` | `float32` | Concentration in ppm. **NaN** where `optical_depth_scale` is used. Range [0.001, 100,000]. Median ~99 ppm. 95th percentile ~6,034 ppm. |
| `optical_depth_scale` | `(M,)` | `float32` | Relative optical depth scale. **NaN** where `ppm` is used. Range [0.01, ~2.0]. |

#### Grouping

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `group_id` | `(30000,)` | `int64` | Exactly 3 rows per group. Same gas composition, different noise/mask augmentations. 1,000,000 total groups. Groups disjoint across files (file `k` → groups `[k×10000, (k+1)×10000)`). |

### 2.3 Critical Data Rules

1. **Placeholder handling:** Channels where `valid_mask == 0` contain the value `1.0` (transmittance baseline). These MUST be zeroed or masked out before any computation — never treated as real signal. This is handled automatically in the `SpectraDataset` class.

2. **Attention vs. Reconstruction Masking:** There are two distinct masking concepts:
   - **Attention masking:** Used in the Transformer encoder to prevent invalid tokens from contributing to other tokens' representations. Invalid tokens receive `-inf` attention scores.
   - **Reconstruction masking:** Used in the MAE to select which valid channels to reconstruct. Only a subset of valid channels are masked for reconstruction.
   These masks are independent — a channel can be valid (attendable) but not masked for reconstruction, and vice versa (though the latter is not useful).

2. **The 83% / 17% split:**
   - **83% of rows** have all components labeled with `component_ppm` → **"ppm-usable"**. These are the only rows eligible for concentration regression.
   - **17% of rows** contain at least one component with `optical_depth_scale` instead of ppm → **"ODS-contaminated"**. These rows CAN be used for: (a) self-supervised pretraining (no labels needed), (b) multi-label gas detection (presence/absence is known), but CANNOT be used for concentration regression.
   - The two label types are **mutually exclusive per entry** (verified: 0 violations across 3M rows).

3. **Transmittance vs. Absorbance:**
   - Raw data is in transmittance-like space (T ≈ 1.0 for no absorption, T → 0 for strong absorption).
   - Absorbance: `A = −log₁₀(T)`. Beer-Lambert law states `A = ε·c·l`, which is **linear** in concentration `c`.
   - **Implication:** PLSR and linear methods should benefit from absorbance representation. Neural methods may handle either. We evaluate both representations and report which performs better.
   - **Edge case:** Some channels have T slightly > 1.0 (instrument artifact or normalization), producing negative absorbance. Clip `T` to `[ε, ∞)` before log transform where `ε = 1e-6`.

4. **Group leakage safeguard:**
   - Intra-group MSE ~0.0003 vs. inter-group MSE ~0.019 (**65× ratio**). Leaking even one group member across splits would dramatically inflate metrics.
   - **All splits MUST be by `group_id`**. All 3 rows of a group go to the same partition.
   - Verification: programmatically assert `train_groups ∩ val_groups ∩ test_groups = ∅` before any training begins. This is implemented and tested in M0.

### 2.4 Split Strategy

| Partition | Groups | Rows | Purpose |
|-----------|--------|------|---------|
| Train | 800,000 (80%) | 2,400,000 | Pretraining (all rows) + supervised training (10% labeled subset) |
| Validation | 100,000 (10%) | 300,000 | Hyperparameter tuning, early stopping, threshold selection |
| Test | 100,000 (10%) | 300,000 | Final evaluation only — never accessed during development |

**Labeled Subset Selection:**
- The 10% labeled subset is selected from the TRAINING groups only.
- Selection is done at the GROUP level: we sample 10% of training groups.
- A group is eligible for the labeled subset ONLY if ALL 3 of its rows are ppm-usable (no ODS entries).
- This ensures that the labeled training data contains only rows suitable for concentration regression.

**Labeled data budget for downstream heads:**
- ppm-usable training rows: ~83% × 2,400,000 ≈ 1,992,000
- **10% labeled budget** = ~199,200 rows for all supervised methods (SFM downstream, from-scratch baseline, PLSR)
- Sampled deterministically with `seed=42` for reproducibility
- Same labeled subset used by ALL supervised methods for fair comparison
- **Important:** Label eligibility is checked at the ROW level. A group is included in the labeled subset only if ALL 3 of its rows are ppm-usable. This ensures no information leakage from ODS-containing rows into the labeled training set.

---

## 3. Self-Supervised Pretraining — Masked Spectral Autoencoder (MAE)

### 3.1 Architecture Overview

```
Input spectrum (B, 257) + valid_mask (B, 257)
    ↓
Channel/Patch Tokenization: (B, T, D) where T = 257/P tokens, D = embed_dim
    ↓
+ Learnable Positional Encoding (T, D)
    ↓
Random masking: 25% of VALID tokens replaced with learnable [MASK] token
    ↓
Transformer Encoder (only unmasked + [MASK] tokens attend)
    ↓
Lightweight Transformer Decoder (1 layer)
    ↓
Linear projection → Reconstructed spectrum at masked positions
    ↓
Loss: MSE computed ONLY on (masked ∩ valid) channels
```

### 3.2 Encoder Specification

| Hyperparameter | Default | Search Range | Notes |
|----------------|---------|-------------|-------|
| `patch_size` P | 1 | {1, 4, 8} | P=1 = channel-level tokens (257 tokens). P>1 reduces sequence length. |
| `embed_dim` | 128 | {64, 128, 256} | Token embedding dimension |
| `num_layers` | 4 | {3, 4, 6} | Transformer encoder layers |
| `num_heads` | 4 | {2, 4, 8} | Multi-head attention heads (must divide `embed_dim`) |
| `ffn_dim` | 512 | {256, 512, 1024} | Feed-forward network hidden dimension |
| `dropout` | 0.1 | {0.05, 0.1, 0.15} | Applied in attention and FFN |
| **Total params** | **< 5M** | — | Hard constraint from task specification |

**Positional encoding:** Learnable embeddings of shape `(T, embed_dim)`. Not sinusoidal — learnable allows the model to discover the spectral axis structure.

**Attention masking:** Invalid tokens (from `valid_mask == 0`) receive `-inf` attention scores so they never contribute to other tokens' representations.

### 3.3 Masking Strategy

- **Mask ratio:** 25% of valid channels per sample (configurable 20–30%).
- **Constraint:** NEVER mask already-invalid channels. Masking is applied only to positions where `valid_mask == 1`.
- **Minimum valid unmasked:** Ensure at least 50% of valid channels remain unmasked per sample (prevents degenerate cases where a row with only 45 valid channels has nearly all masked).
- **Mask token:** Learnable embedding vector of dimension `embed_dim`, shared across all masked positions.

### 3.4 Decoder

| Parameter | Value |
|-----------|-------|
| Layers | 1 Transformer layer |
| Hidden dim | 64 |
| Heads | 2 |
| Output | Linear projection to patch dimension (P channels) |

The decoder receives: encoder output at unmasked positions + mask tokens at masked positions, plus positional encodings re-added.

### 3.5 Loss Function

```
L_reconstruct = (1/N_masked) × Σ_{i ∈ masked ∩ valid} (x̂_i − x_i)²
```

- Computed **only** on the intersection of masked and valid channels.
- Optional auxiliary loss on unmasked valid channels with weight λ = 0.01 (regularization to prevent encoder from ignoring unmasked positions).

### 3.6 Reconstruction Baseline

To establish meaningful convergence criteria, we define a simple spectral mean baseline:

```
baseline_pred = mean(spectrum[valid_mask])  # scalar
baseline_pred_full = baseline_pred * ones(257)  # broadcast to all channels
L_baseline = (1/N_masked) × Σ_{i ∈ masked ∩ valid} (baseline_pred_full[i] − x_i)²
```

A successful MAE training run must achieve `L_reconstruct < 0.8 × L_baseline` on validation data, demonstrating that the model learns to reconstruct better than global mean interpolation.

### 3.7 Training Configuration

| Parameter | Value |
|-----------|-------|
| Data | 2.4M training spectra (all rows, no labels needed) |
| Batch size | 512 |
| Optimizer | AdamW (β₁=0.9, β₂=0.95) |
| Learning rate | 1e-4 |
| Weight decay | 0.05 |
| LR schedule | Cosine decay with 5-epoch linear warmup |
| Epochs | 50–100 (early stopping on val reconstruction loss, patience 10) |
| Mixed precision | fp16 via `torch.cuda.amp` |
| Gradient clipping | Max norm 1.0 |

---

## 4. Downstream Heads

### 4.1 Feature Extraction

The pretrained encoder is **frozen** (`requires_grad=False` on all parameters). Features are extracted via **mean pooling over valid tokens only**:

```python
features = encoder(spectrum, valid_mask)  # (B, T, D)
# Mean pool only valid token positions → (B, D)
```

### 4.2 Multi-Label Gas Detection Head

| Property | Specification |
|----------|---------------|
| Input | Pooled features `(B, embed_dim)` |
| Architecture | Linear(embed_dim, 256) → GELU → Dropout(0.1) → Linear(256, num_classes) |
| Output | `(B, num_classes)` logits → sigmoid at inference |
| Loss | BCE with logits; per-class positive weight = `(N_neg / N_pos)` capped at 100 |
| Classes | All ~4,632 observed gas IDs (evaluate top-K subsets as ablation) |
| Eligible rows | ALL labeled rows (both ppm-usable and ODS rows — presence is known for both) |
| Threshold | Per-class threshold optimized on validation set via F1 maximization |

### 4.3 Concentration Regression Head

| Property | Specification |
|----------|---------------|
| Input | Pooled features `(B, embed_dim)` |
| Architecture | Linear(embed_dim, 256) → GELU → Dropout(0.1) → Linear(256, num_classes) |
| Output | `(B, num_classes)` predicted concentrations |
| **Target transform** | **`y = log₁₀(ppm + 1)`** — compresses the 5-order-of-magnitude range [0.001, 100000] and stabilizes MSE loss. Predictions inverted via `ppm = 10^ŷ − 1`. |
| Loss | Huber loss (δ=1.0) on transformed targets; masked to only **present** gases in each sample |
| Eligible rows | **Only ppm-usable rows** (83% of data). Rows with any ODS entry excluded. |
| Absent gases | Loss contribution = 0 for gases not present in a sample. Prediction **must be explicitly masked** at inference time for absent gases (e.g., set to NaN or a sentinel value). |

**Why `log₁₀(ppm + 1)`:** The raw ppm range spans 5 orders of magnitude (0.001 to 100,000). MSE loss on raw ppm would be dominated by high-concentration gases. Log transform equalizes the importance of trace-level and high-concentration gases. The `+1` offset prevents `log(0)` for absent gases.

### 4.4 Combined Training

```
L_total = L_detection + α × L_regression
```

where `α = 1.0` (tunable). Both losses backpropagate only through the MLP heads; the encoder is frozen.

### 4.5 Training Budget

| Parameter | Value |
|-----------|-------|
| Labeled data | ~199,200 rows (10% of ppm-usable training rows) |
| Batch size | 256 |
| Optimizer | AdamW |
| LR | 1e-3 |
| Epochs | 30 |
| Early stopping | Patience 10 on validation combined loss |

---

## 5. Baselines

### 5.1 Classical Baseline — PLSR

| Property | Specification |
|----------|---------------|
| Method | `sklearn.cross_decomposition.PLSRegression` |
| Input | 257-channel spectra; invalid channels imputed with training-set per-channel mean |
| Components | Selected via 5-fold CV on training set, up to `max_components=50` |
| Gas detection | Threshold PLSR regression outputs; per-gas threshold optimized on validation set |
| Concentration | Direct PLSR output (multi-output regression) |
| Representation | Evaluate **both** transmittance and absorbance inputs; report better result |
| Training data | **Same** 10% labeled subset as neural methods |

**Scalability note:** With ~4,632 classes and ~199k training rows of 257 features, PLSR may need to be trained per-gas or on a top-K subset. If full multi-output PLSR is infeasible, train one PLSR model per top-50 most frequent gases and report that subset.

### 5.2 From-Scratch Neural Baseline

| Property | Specification |
|----------|---------------|
| Encoder | **Identical architecture** to MAE encoder (same hyperparameters) |
| Initialization | Random (Xavier/Kaiming) — **no pretraining** |
| Downstream heads | Same detection + regression heads as §4.2–4.3 |
| Training | End-to-end (encoder + heads jointly) on **same** 10% labeled data |
| Purpose | Isolates the value of self-supervised pretraining. If pretrained-frozen > from-scratch, pretraining is validated. |

---

## 6. Metric Suite

### 6.1 Core Metrics

| Task | Metric | Formula / Definition |
|------|--------|---------------------|
| **Detection** | Per-gas F1 | `2·P·R / (P+R)` per gas |
| **Detection** | Macro F1 | Unweighted mean of per-gas F1 scores |
| **Detection** | Micro F1 | F1 from globally pooled TP/FP/FN |
| **Detection** | Precision / Recall | Per-gas and aggregate |
| **Regression** | Per-gas MAE | `mean(|ŷ − y|)` in ppm, per gas |
| **Regression** | Per-gas R² | `1 − SS_res / SS_tot` per gas |
| **Regression** | MAPE | `mean(|ŷ − y| / max(y, ε)) × 100%`, ε=0.01 to avoid division by zero |
| **Reconstruction** | MSE | Averaged over masked ∩ valid channels |
| **Reconstruction** | Cosine similarity | Between predicted and true vectors at masked positions |

### 6.2 Diagnostic Metrics

| Metric | Purpose |
|--------|---------|
| **Data efficiency curve** | Performance at {1%, 5%, 10%, 25%, 50%, 100%} of labeled data for all methods. Demonstrates where pretraining advantage is largest. |
| **Latent structure** | t-SNE and UMAP of encoder features colored by (a) dominant gas, (b) number of components, (c) total concentration. Quantified via silhouette score if clusters are coherent. |
| **Attention maps** | (Optional) Per-head attention weights to identify which spectral regions the model focuses on per gas. |

### 6.3 Statistical Rigor

- Neural methods: report **mean ± std over 3 random seeds** (downstream training only; pretraining uses 1 seed due to cost).
- PLSR: deterministic (no seed variation).
- Significance: if mean difference < 1 std, report as "not statistically distinguishable."

---

## 7. Distortion Robustness Experiments

All distortions applied **at test time only** to clean test spectra. Models never see distorted data during training.

| Distortion | Parameters | Implementation | Physical Motivation |
|------------|------------|----------------|---------------------|
| **Additive Gaussian noise** | SNR ∈ {500, 1000, 2000, 3000} | `x + N(0, σ²)` where `σ = mean(x_valid) / SNR` | Detector thermal noise |
| **Polynomial baseline drift** | Degree ∈ {1, 2, 3}, amplitude ∈ {0.01, 0.03, 0.05} | Add `Σ aₖ·wₖ` evaluated at normalized wavenumber positions, `aₖ ~ U(-amp, amp)` | Optical path drift, source intensity variation |
| **Wavenumber shift** | ±1, ±2, ±3 channels (~±20, ±40, ±60 cm⁻¹) | Cubic interpolation on shifted wavenumber grid; update `valid_mask` at boundaries | Interferometer calibration drift |
| **Random channel dropout** | 5%, 10%, 20% of valid channels | Set random valid channels to 0 and mark invalid | Detector pixel failure |

**Reporting format:** Per-method degradation curves:
- x-axis: distortion severity level
- y-axis: metric (F1 or MAE)
- One curve per method (SFM-frozen, SFM-finetuned, from-scratch, PLSR)
- Error bars from 3 seeds (neural) or 3 random distortion draws (PLSR)

---

## 8. Comparison Protocol

### 8.1 Model Variants

| Variant | Encoder | Downstream | Training Data |
|---------|---------|------------|---------------|
| **SFM-frozen** | MAE-pretrained, **frozen** | MLP heads only | 10% labeled |
| **SFM-finetuned** | MAE-pretrained, **unfrozen** (low LR) | MLP heads | 10% labeled |
| **From-scratch** | Random init, trainable | MLP heads | 10% labeled, end-to-end |
| **PLSR** | N/A | PLS regression | 10% labeled |

### 8.2 Fairness Constraints

- **Identical test set** for all methods (100k groups = 300k rows)
- **Identical labeled training subset** for all supervised methods (~199k rows)
- **Identical distorted test spectra** for robustness evaluation
- **Same evaluation code** computing all metrics for all methods

---

## 9. Interactive HTML Report Specification

**Deliverable:** A single, self-contained `report.html` file that opens in any modern browser with no server or external dependencies.

### 9.1 Technology Stack

- **Charts:** Plotly.js (CDN `<script>` tag with inline fallback)
- **Layout:** Responsive CSS Grid/Flexbox
- **Interactivity:** Zoom, pan, hover tooltips, click-to-filter on all charts
- **Data:** All plot data embedded as inline JSON within `<script>` tags

### 9.2 Required Sections

| # | Section | Content |
|---|---------|---------|
| 1 | **Executive Summary** | Key findings in 3-5 bullet points; best method per task |
| 2 | **Methodology Overview** | Architecture diagram (SVG/HTML), training pipeline, data flow |
| 3 | **Comparative Performance Table** | All methods × all metrics; sortable columns; highlight best per metric |
| 4 | **Per-Gas Breakdown** | Searchable/filterable table: gas name, formula, CAS, F1, MAE, R², support count |
| 5 | **Reconstruction Quality** | Interactive overlays: original vs. reconstructed spectra (5–10 examples); valid/masked channel annotations; error heatmap |
| 6 | **Embedding Visualization** | Interactive t-SNE/UMAP scatter (Plotly.js): color by dominant gas, size by concentration; dropdown to switch coloring |
| 7 | **Robustness Curves** | Line plots: F1 and MAE vs. distortion level; one subplot per distortion type; one line per method |
| 8 | **Data Efficiency Curves** | Line plot: F1 vs. labeled fraction {1%, 5%, 10%, 25%, 50%, 100%}; one line per method |
| 9 | **LLM Explanation Examples** | 5–10 example spectra with model predictions + LLM-generated natural-language explanations |

---

## 10. Scientific Risks & Mitigations

| # | Risk | Severity | Mitigation |
|---|------|----------|------------|
| 1 | **Sparse label distribution** — 5,336 gas classes but ~4,632 observed; most gases appear in <1% of rows. Long-tail class imbalance. | High | Positive-weight balancing in BCE (capped at 100×); evaluate top-K frequent gases separately; report macro F1 (penalizes poor rare-gas performance) and micro F1 (rewards frequent-gas performance). |
| 2 | **Beer-Lambert linearity** — Transmittance is multiplicative (`T = ∏ Tᵢ`), not additive. PLSR and linear methods are mismatched in T-space. Neural methods may implicitly learn the nonlinearity, but regression targets in ppm assume linearity. | Medium | Evaluate both T and −log(T) representations. Log-transform regression targets. Report which representation wins for each method. |
| 3 | **Mask collapse** — If masking ratio is too low or valid channels too few, reconstruction becomes trivially interpolatable from neighbors (spectral smoothness). Model learns local interpolation, not chemical semantics. | Medium | Monitor whether encoder features cluster by gas composition (t-SNE). If no structure, increase mask ratio or switch to patch-level masking (P=4 or P=8) to force longer-range prediction. |
| 4 | **Group leakage** — 65× intra-vs-inter-group MSE ratio means any group split violation catastrophically inflates metrics. | Critical | Automated assertion at data loading: verify no `group_id` appears in multiple partitions. Unit test in M0. |
| 5 | **ODS vs. ppm distribution bias** — The 17% ODS rows may have systematically different gas compositions or concentration ranges, biasing the concentration model if their spectra differ. | Low | Compare gas-ID frequency distributions between ppm-usable and ODS-only rows. If significant divergence, note in report as limitation. |
| 6 | **Low dimensionality skepticism** — 257 channels is tiny compared to NLP/vision. Self-supervised pretraining may not learn representations richer than simple per-channel statistics. | Medium | **This is the core hypothesis we are testing.** Data efficiency curves directly measure whether pretraining helps. If the pretrained model equals the from-scratch baseline, that is a valid (negative) scientific result worth reporting. |
| 7 | **Computational budget** — 2.4M rows × 257 channels × 50–100 epochs is tractable but non-trivial. Full pretraining may take 6–12 hours on a single GPU. | Low | Mixed precision (fp16); gradient accumulation if batch size limited by VRAM; early stopping; start with 10-epoch quick validation runs before committing to full training. |

---

## 11. Grading Ambiguity

The task PDF assigns the following weights:

| Step | Weight | Nature |
|------|--------|--------|
| 1 — Conceptual Research | 20% | Required |
| 2 — Physical Simulation (HITRAN) | 25% | Explicitly marked **"optional bonus"** |
| 3 — Self-Supervised Pretraining | 30% | Required |
| 4 — Gas ID & Quantification | 30% | Required |
| 5 — Classical Benchmarking | 25% | Required |

**Required steps total: 20 + 30 + 30 + 25 = 105%.** This exceeds 100%, suggesting the grading is either (a) weighted with an implicit normalization to 100%, or (b) intentionally allows >100% scores from mandatory content alone.

**Our strategy:**
1. **Prioritize Steps 3 + 4 (60%)** — the core modeling work: pretraining + downstream evaluation.
2. **Step 5 (25%)** — classical baseline and comparison framework.
3. **Step 1 (20%)** — conceptual writeup (low implementation cost, high documentation value).
4. **Step 2 (25% bonus)** — HITRAN simulation, attempted only after Steps 1/3/4/5 are complete and validated.

HITRAN/HAPI integration is deferred to after the core pipeline is validated. It will not block any milestone through M6.

**Important Clarification on Test Set Usage:**
- No test set labels or statistics are used for model selection, hyperparameter tuning, or threshold setting.
- All such decisions are made using the validation set only.
- The test set is accessed exactly once, at the very end of the project, for final evaluation and reporting.

---

## Appendix A: Glossary

| Term | Definition |
|------|-----------|
| **Transmittance (T)** | Fraction of incident light transmitted. T=1 → no absorption; T=0 → complete absorption. |
| **Absorbance (A)** | `A = −log₁₀(T)`. Linear in concentration via Beer-Lambert law. |
| **ppm** | Parts per million. Concentration unit. |
| **ODS** | Optical Depth Scale. Dimensionless relative absorption strength. Not convertible to ppm. |
| **ILS** | Instrument Line Shape. Convolution kernel modeling spectrometer resolution. |
| **PLSR** | Partial Least Squares Regression. Classical chemometric method. |
| **MAE** | Masked Autoencoder. Self-supervised method that learns to reconstruct masked input tokens. |
| **SFM** | Spectral Foundation Model. The pretrained encoder as a reusable feature extractor. |
| **CAS** | Chemical Abstracts Service registry number. Unique identifier for chemical substances. |
