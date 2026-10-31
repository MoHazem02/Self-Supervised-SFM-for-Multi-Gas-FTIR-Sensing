# M5-A latent-space analysis and sensitivity audit

## Status and scope

The M5-A pipeline and artifact-only sensitivity audit have been implemented
and run. The saved embedding artifact contains 5,000 validation groups with
one representative spectrum per group. Existing UMAP/t-SNE visualizations and
the sensitivity outputs are present under `outputs/m5/latent_analysis/`.

The sensitivity audit reads the saved embedding/label NPZ, calculates exact
cosine neighbors, and performs post-hoc label comparisons. It does not load
raw spectra or a model and does not run embedding extraction, inference,
training, UMAP, or t-SNE. Do not rerun the earlier expensive notebook sections
to inspect the sensitivity results.

## Inputs and provenance

- Checkpoint: `outputs/m2/full_train_5epochs/best.pt`
- Training-fitted normalizer: `outputs/m2/full_train_5epochs/normalizer.npz`
- Saved validation embeddings and compact component labels:
  `outputs/m5/latent_analysis/validation_embeddings.npz`
- Manifest: `outputs/m5/latent_analysis/manifest.json`
- Split: deterministic group-aware 80/10/10 split, seed 42. The selected
  5,000 groups are drawn from validation with seed 2027; test overlap is zero.
- One spectrum per group: earliest indexed row in the sorted HDF5 file / row
  order. The three sibling rows are checked for consistent component IDs
  before extraction.
- Representation: complete, unmasked pretrained encoder input; saved
  training normalizer and validity mask; valid-token mean pooling matching
  downstream frozen-encoder use.
- Labels and component names are joined only after extraction. Neither labels
  nor concentrations are used to construct embeddings or tune reduction.

The manifest records the above provenance and the reduction settings. UMAP
uses the standard two-dimensional UMAP layout with exact cosine neighbors
precomputed by scikit-learn to avoid the previously observed PyNNDescent
approximate-neighbor failure. t-SNE remains the existing seeded scikit-learn
run. Both saved HTML files embed Plotly JavaScript locally. The gas15 plots
are versioned outputs; the original plot files remain present.

## Sensitivity audit method

The notebook section `m5a-sensitivity-audit` calls reusable functions in
`scripts/latent_analysis.py` and writes the audit JSON, per-gas CSV, and
manifest metadata.

1. For each of 5,000 samples, exact cosine distance is used to find 10 nearest
   *other* samples. This produces 50,000 query-neighbor pairs.
2. Gas labels are represented as sets of component IDs. Jaccard is 1 for two
   empty sets and 0 when exactly one set is empty.
3. The audit reports the original mean (both-empty = 1) and the adjusted mean
   that excludes only both-empty pairs. One-empty pairs stay in the adjusted
   metric as zero.
4. An ordinary random baseline samples 50,000 distinct-index pairs with seed
   2031. It applies the same both-empty exclusion for its adjusted mean.
5. The cardinality-matched baseline creates one random pair per observed
   neighbor pair. Each endpoint has the same number of component labels as
   the corresponding observed endpoint; endpoints must have different sample
   indices. It uses the audit RNG and the same exclusion convention. Attempted,
   matched, and unmatched counts are reported.
6. For each component, the per-gas report conditions on query samples whose
   label set contains that component. It reports the fraction of their
   10-neighbor slots whose labels also contain it, global sample prevalence,
   and expected presence for a distinct uniformly random partner. Enrichment
   is the observed neighbor presence rate divided by this random expectation.
   The support threshold is 20 groups; below-threshold components are retained
   and flagged.

The visualization dropdown represents each gas independently as absent or
present; gases are not treated as mutually exclusive classes. It preserves
group ID, representative row, and gas names on hover, with up to 15 selected
frequent gases.

## Generated sensitivity results

These are the values currently stored in
`outputs/m5/latent_analysis/neighborhood_sensitivity.json`:

| Quantity | Result |
|---|---:|
| Selected validation groups | 5,000 |
| Empty-label samples | 23 (0.460%) |
| Observed neighbor pairs | 50,000 |
| Observed pairs: both endpoints empty | 55 (0.110%) |
| Observed pairs: exactly one endpoint empty | 212 (0.424%) |
| Observed pairs: both endpoints non-empty | 49,733 |
| Observed mean Jaccard, both-empty = 1 | 0.117823 |
| Observed mean Jaccard, excluding both-empty | 0.116852 |
| Ordinary random mean, both-empty = 1 | 0.057780 |
| Ordinary random mean, excluding both-empty | 0.057742 |
| Cardinality-matched mean, excluding both-empty | 0.062333 |
| Cardinality-matched pairs matched / unmatched | 50,000 / 0 |
| Components represented in sample | 1,686 |
| Components meeting support >= 20 | 108 |

Empty-label pairs make only a small numerical difference to the observed
mean in this sample (0.117823 to 0.116852); they do not explain the observed
neighbor/random gap. The cardinality-matched baseline is above the ordinary
adjusted random baseline, but below the adjusted observed-neighbor score.
These comparisons are descriptive and do not establish statistical
significance or generalization.

The untouched original `neighborhood_summary.json` reports a random-pair
baseline of 0.057708. That value is from the original baseline generation
(manifest seed 42), not the sensitivity audit's seed-2031 random draw. Keep
the two baselines distinct when comparing or reporting results.

The CSV includes every represented component and these columns:

- `component_id`, `component_name`
- `positive_sample_support`, `minimum_support`, `meets_minimum_support`
- `global_prevalence`
- `positive_query_neighbor_count`, `positive_query_neighbor_comparisons`
- `neighbor_presence_rate`
- `random_pair_expected_neighbor_presence_rate`
- `enrichment_ratio_vs_random_pair_expectation`
- `interpretation_note`

For orientation only, the highest supported enrichment in the current CSV is
`Freon_F113` (support 195; neighbor presence 0.8964; distinct-random reference
0.03881; enrichment about 23.10). This extreme value should be treated as a
review flag, not a discovery or claim of gas separability. Before any such
claim, investigate label provenance, mixture co-occurrence, repeated patterns
across distinct groups, and the behavior under a pre-specified independent
analysis.

## Interpretation limits

- This is a descriptive neighborhood-label diagnostic, not a classifier,
  classification accuracy, causal analysis, or proof that a gas is
  separable in the embedding.
- The result is based on one fixed 5,000-group validation sample and one
  random seed. There are no confidence intervals, hypothesis tests, or
  multiple-comparison correction.
- The cardinality-matched baseline controls only the number of labels at each
  endpoint. It samples from the same validation pool and does not control gas
  prevalence, co-occurrence structure, or any other covariate.
- Per-gas neighbor rates are conditional on positive query samples and can be
  unstable for low support. The minimum-support flag is descriptive; it does
  not remove rare gases from the output. A zero-prevalence component has no
  defined enrichment and should be handled as missing, not interpreted as
  zero separation.
- Gas-presence plotting is multi-label. A sample can be present in several
  gas traces/options and must not be interpreted as a mutually exclusive
  class.
- Do not use test spectra or test labels for embedding analysis or tuning.
  Labels remain strictly post-hoc.

## Artifact inventory

Under `outputs/m5/latent_analysis/`:

- `validation_embeddings.npz` — compact embeddings, sampled group IDs,
  representative row indices, and compact component-ID labels; no raw spectra.
- `manifest.json` — checkpoint/normalizer, split and sampling, reduction,
  and sensitivity settings, including `results_generated: true`.
- `neighborhood_summary.json` — original neighborhood metric; retained
  unchanged by the audit.
- `neighborhood_sensitivity.json` — empty-label counts/means, random and
  cardinality-matched pair summaries, and observed endpoint cardinalities
  (the explicit endpoint arrays make this file roughly 1 MB).
- `per_gas_neighborhood_analysis.csv` — component-level descriptive statistics.
- `umap_validation_embeddings.html`,
  `tsne_validation_embeddings.html` — original interactive plots.
- `umap_validation_embeddings_gas15.html`,
  `tsne_validation_embeddings_gas15.html` — versioned plots with up to 15
  per-gas presence/absence options.
- `reports/final_interactive_report.html` — report embeds the saved UMAP/t-SNE
  graph divs and their matching data initializers, with a single local Plotly
  runtime. The final-report builder extracts the initializer by the graph
  div ID; do not copy the Plotly bundle as a figure initializer.
- The report intentionally omits the 1,686-row component table. It retains a
  compact top-40 enrichment chart; the full per-component data remain in the
  CSV above.

## Notebook handoff

Notebook: `notebooks/05a_latent_space_analysis.ipynb`.

- To reproduce **only the artifact audit** in a fresh kernel, run `m5a-setup`
  and then `m5a-sensitivity-audit`. These cells load the existing NPZ; they do
  not require rerunning the split scan, extraction, or dimensionality
  reduction cells. The audit cell explicitly imports its loader/writer to
  prevent a `NameError` when run independently after setup.
- The audit cell rewrites `neighborhood_sensitivity.json`,
  `per_gas_neighborhood_analysis.csv`, and sensitivity fields in
  `manifest.json`. Preserve/copy them before experimenting with changed
  parameters if the current recorded results must remain reproducible.
- `m5a-refresh-gas-plots` is optional and requires `umap_coordinates` and
  `tsne_coordinates` already in the current kernel. It only writes versioned
  HTML; it does not run UMAP or t-SNE. The current versioned outputs are
  already present.
- Do not rerun `m5a-extraction` or `m5a-reduction` merely to inspect the audit.
  If a full pipeline rerun is explicitly required, follow the notebook's
  sections in order and expect extraction and reductions to take time.

## Verification recorded

- M5-A focused unit tests: 18 passed, using synthetic data for reduction and
  audit behavior.
- `py_compile`, notebook JSON/code-cell syntax validation, audit-cell
  artifact-only scope checks, and `git diff --check` passed.
- The real saved-artifact sensitivity audit was run in the notebook and its
  generated outputs were checked. No model was loaded or inference/training
  performed as part of the sensitivity audit.
- Final report tests verify that extraction selects a graph's matching
  initializer rather than a `Plotly.newPlot` occurrence inside the library.
  Browser validation confirmed both embedded latent plots render 5,000 points,
  expose the Plotly toolbar, and respond to zoom/reset; the page contains one
  Plotly.js bundle and no component table.
