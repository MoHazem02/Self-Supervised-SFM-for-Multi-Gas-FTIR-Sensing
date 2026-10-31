# M5 Wavenumber-Shift Sensitivity Investigation

This is a read-only investigation of the saved M5 CSV results and shift code. No models were trained, no inference was run, no source was changed, and neither CSV was modified.

## What the shift code does

In `scripts/plsr_benchmark.py`, `distort_batch()` casts a nonzero severity to an integer and applies `scipy.ndimage.shift` separately to each row:

- The spectrum values are shifted on axis 1 (`shift=(0.0, float(shift))`) with cubic spline interpolation (`order=3`, `prefilter=True`), constant-zero boundary extension (`mode="constant", cval=0.0`).
- A **positive** offset moves features toward higher channel indices. A **negative** offset moves features toward lower indices. A small synthetic check gave `[0, 1, 2, 3, 4]` shifted +2 as `[0, 0, 0, 1, 2]`, and shifted -2 as `[2, 3, 4, 0, 0]`.
- There is no circular roll and **channels do not wrap around**. Channels shifted beyond either edge are replaced by the constant value zero.
- The validity mask is shifted separately with nearest-neighbor interpolation (`order=0`, `prefilter=False`) and zero boundary fill, then thresholded back to boolean. This translates valid/invalid status in the same direction and marks newly exposed boundaries invalid. Values outside that shifted mask are finally set to zero.

There is a mask/interpolation mismatch worth noting: the signal uses a cubic interpolation footprint, while validity uses nearest-neighbor sampling. Thus a destination channel marked valid can have a cubic estimate influenced by zero-filled invalid source channels near a mask boundary or an internal invalid gap. The final zeroing guarantees invalid **destinations** are zero, but it does not remove invalid-source contributions from cubic estimates at valid destinations. The raw input invalid channels are already zeroed by the dataset loader.

This is a reasonable simple perturbation of spectral registration: it translates the sampled trace and interpolates its shape instead of scrambling channels. It also has limitations. It shifts by an integer **channel index**, not a calibrated wavenumber displacement; this code does not consult the HDF5 wavenumber axis to convert channels into cm⁻¹ or establish that a fixed channel step represents a uniform physical offset. Constant-zero edges plus the translated mask also remove coverage at one boundary. Therefore the perturbation preserves local band structure approximately, but is not a full instrument-calibration model and can introduce boundary/mask artifacts. It does not wrap.

## Clean and shifted metrics

Values below are `macro F1 / micro F1; macro MAE / macro RMSE` (concentration errors in ppm), copied from `comparison_summary.csv`.

| Method | Clean | -3 channels | -2 channels | +2 channels | +3 channels |
|---|---|---|---|---|---|
| PLSR — transmittance | 0.1481 / 0.1556; 990.1 / 3671.7 | 0.0924 / 0.1343; 996.9 / 3726.7 | 0.1145 / 0.1419; 1002.5 / 3751.6 | 0.1072 / 0.1381; 1001.9 / 3627.5 | 0.0661 / 0.0823; 1015.3 / 3642.9 |
| PLSR — absorbance | 0.1410 / 0.1448; 987.8 / 3679.9 | 0.0866 / 0.1302; 1495.0 / 4398.1 | 0.1074 / 0.1360; 1373.3 / 4311.2 | 0.1044 / 0.1313; 1126.9 / 3954.5 | 0.0669 / 0.0921; 1030.3 / 3713.9 |
| Pretrained frozen | 0.1017 / 0.1043; 796.9 / 3199.6 | 0.0903 / 0.1005; 882.5 / 3203.0 | 0.0959 / 0.1041; 823.0 / 3184.5 | 0.0895 / 0.0885; 823.2 / 3218.5 | 0.0801 / 0.0855; 849.1 / 3217.9 |
| From scratch | 0.1537 / 0.1740; 631.0 / 2515.4 | 0.0687 / 0.1243; 3638.6 / 5499.4 | 0.0979 / 0.1854; 2228.8 / 4067.0 | 0.0658 / 0.1343; 4373.3 / 6489.7 | 0.0521 / 0.1246; 5836.4 / 8035.8 |

From-scratch concentration macro MAE rises by **3,742.38 ppm (+593%)** at +2 and **5,205.50 ppm (+825%)** at +3 versus clean. Macro RMSE rises by **3,974.31 ppm (+158%)** and **5,520.39 ppm (+220%)**, respectively. Its detection macro F1 also falls from 0.1537 clean to 0.0658 at +2 and 0.0521 at +3. The sign asymmetry is substantial: -3 has lower errors than +3, though still much worse than clean.

## From-scratch gases driving concentration degradation

The tables rank per-gas increases from clean to the indicated shift. `Δ MAE` / `Δ RMSE` are each gas's change in ppm. The final column is that gas's contribution to the 108-class macro-error increase (`delta / 108`), not a pooled-row contribution. Component IDs are included because some gas names occur under more than one component ID.

### +2 channels

| Error ranking | Component ID — gas | Clean → shifted error (ppm) | Increase (ppm) | Macro-average contribution (ppm) |
|---|---|---:|---:|---:|
| MAE 1 | 104 — NitrogenTrifluoride_NF3 | 1,638.61 → 17,872.39 | +16,233.78 | +150.31 |
| MAE 2 | 90 — HydrogenSulfide_H2S | 1,405.80 → 17,538.72 | +16,132.92 | +149.38 |
| MAE 3 | 37 — HydrogenSulfide_H2S | 1,154.86 → 16,845.03 | +15,690.17 | +145.28 |
| MAE 4 | 33 — HeptaFluoroPropane_C3HF7 | 824.92 → 13,603.48 | +12,778.55 | +118.32 |
| MAE 5 | 89 — SulfurHexafluoride_SF6 | 3,525.57 → 15,720.46 | +12,194.88 | +112.92 |
| RMSE 1 | 37 — HydrogenSulfide_H2S | 4,977.20 → 27,477.82 | +22,500.62 | +208.34 |
| RMSE 2 | 90 — HydrogenSulfide_H2S | 5,905.01 → 28,362.87 | +22,457.86 | +207.94 |
| RMSE 3 | 104 — NitrogenTrifluoride_NF3 | 6,713.87 → 27,986.32 | +21,272.45 | +196.97 |
| RMSE 4 | 33 — HeptaFluoroPropane_C3HF7 | 3,410.24 → 19,203.71 | +15,793.48 | +146.24 |
| RMSE 5 | 18 — CarbonyFluoride_COF2 | 4,394.61 → 15,531.83 | +11,137.22 | +103.12 |

### +3 channels

| Error ranking | Component ID — gas | Clean → shifted error (ppm) | Increase (ppm) | Macro-average contribution (ppm) |
|---|---|---:|---:|---:|
| MAE 1 | 90 — HydrogenSulfide_H2S | 1,405.80 → 23,877.79 | +22,471.99 | +208.07 |
| MAE 2 | 104 — NitrogenTrifluoride_NF3 | 1,638.61 → 22,973.37 | +21,334.76 | +197.54 |
| MAE 3 | 37 — HydrogenSulfide_H2S | 1,154.86 → 21,394.03 | +20,239.16 | +187.40 |
| MAE 4 | 33 — HeptaFluoroPropane_C3HF7 | 824.92 → 19,286.95 | +18,462.03 | +170.94 |
| MAE 5 | 89 — SulfurHexafluoride_SF6 | 3,525.57 → 19,635.35 | +16,109.78 | +149.16 |
| RMSE 1 | 90 — HydrogenSulfide_H2S | 5,905.01 → 34,927.74 | +29,022.73 | +268.73 |
| RMSE 2 | 37 — HydrogenSulfide_H2S | 4,977.20 → 31,973.76 | +26,996.56 | +249.97 |
| RMSE 3 | 104 — NitrogenTrifluoride_NF3 | 6,713.87 → 33,285.47 | +26,571.60 | +246.03 |
| RMSE 4 | 33 — HeptaFluoroPropane_C3HF7 | 3,410.24 → 25,688.76 | +22,278.52 | +206.28 |
| RMSE 5 | 71 — SulfurDioxide_SO2 | 5,520.61 → 22,192.89 | +16,672.27 | +154.37 |

For +2 and +3, respectively, the top five MAE increases account for about **18.1%** and **17.5%** of the total macro-MAE increase; the top five RMSE increases account for about **21.7%** and **20.4%** of the macro-RMSE increase. The failure is distributed across classes rather than being explained by only one gas. All 108 per-gas MAEs increase at +2 and +3; at +2, only one per-gas RMSE decreases slightly.

## Interpretation: model sensitivity and implementation contribution

The evidence supports **a combination**, with genuine model sensitivity the dominant explanation for the from-scratch collapse:

1. **The code does perform the intended directional perturbation.** It translates the spectrum and mask together, does not wrap, and uses smooth cubic interpolation for signal values. The test-set metrics show a large, method-specific response: from-scratch ppm errors explode at both positive shifts, while transmittance PLSR changes little in ppm MAE/RMSE and the frozen model changes moderately. A shared perturbation implementation cannot by itself explain why only some model/representation combinations fail so severely.
2. **The perturbation has boundary and mask artifacts.** Zero padding discards edge coverage; cubic interpolation of zero-filled invalid inputs plus nearest-neighbor mask movement can contaminate some channels still marked valid. The degree and direction of this effect depend on each sample's mask and spectral edge values.
3. **The directional asymmetry is a caution.** A pure translation on an infinite, uniformly sampled axis is symmetric in magnitude. Here finite support, edge masks, and the nonlinear model can break that symmetry. The much worse +2/+3 from-scratch errors than -2/-3 are consistent with model sensitivity to a particular direction, but could be amplified by edge/mask behavior. The saved metrics alone cannot quantify how much error comes from each source.
4. **The PLSR results also show sign- and representation-dependent behavior.** Absorbance PLSR is far worse at negative shifts than positive shifts for regression, while transmittance PLSR remains comparatively stable. This points to interactions among preprocessing/representation, model fit, and the finite-grid perturbation—not a universal numeric overflow or wraparound bug.

Thus, this is not evidence that the shift routine accidentally wraps channels or shifts the mask in the opposite direction. It is also not a perfectly isolated test of calibration tolerance: the imposed shift combines spectral misregistration with finite-grid coverage changes and mask interpolation effects. The exact physical shift in cm⁻¹ and per-row validity-edge contribution are not recorded in these CSVs.

## Smallest justified next experiment

Run a **paired supervised shift-augmentation ablation on the from-scratch model**, keeping the existing group split, selected labeled training groups, architecture, optimizer, epoch budget, and evaluation code fixed:

1. Control: reproduce the existing from-scratch protocol without augmentation.
2. Treatment: apply the same signal-and-mask shift to training examples only, sampled uniformly from integer offsets `{-3, -2, -1, 0, +1, +2, +3}` (including identity), with a fixed seed. Keep validation/test untouched during fitting.
3. Evaluate both runs on the same clean, -3, -2, +2, and +3 validation scenarios. Pick any augmentation rate/checkpoint using validation only, then make one final test evaluation on those predeclared scenarios.
4. Compare per-gas ppm MAE/RMSE deltas as well as macro/micro detection scores; retain the clean score as a guardrail against trading away nominal performance.

Before interpreting a follow-up as physical calibration robustness, also report the actual wavenumber spacing corresponding to these channel offsets and a simple valid-coverage diagnostic (number/fraction of valid channels lost or gained per row). If that spacing is nonuniform, perturb on the wavenumber axis rather than assuming equal channel increments. Keep the current saved M5 CSVs as the untouched baseline.
