# M5 Classical Benchmark Results Audit

Source: `comparison_summary.csv` and `per_gas_metrics.csv` in this directory. This is a read-only audit; no model training, inference, or CSV changes were performed.

## Clean-test results

All methods were evaluated on 298,179 test rows. Detection macro F1 is the unweighted mean of the 108 per-gas F1 values; micro F1 pools TP, FP, and FN across those gases. Concentration MAE and RMSE are unweighted means of per-gas errors across the 108 common supported classes, in ppm.

| Method | Macro F1 | Micro F1 | Macro MAE (ppm) | Macro RMSE (ppm) | Mean per-gas R² |
|---|---:|---:|---:|---:|---:|
| PLSR — transmittance | 0.1481 | 0.1556 | 990.09 | 3,671.67 | -1.1272 |
| PLSR — absorbance | 0.1410 | 0.1448 | 987.84 | 3,679.89 | -2.4184 |
| Pretrained frozen | 0.1017 | 0.1043 | 796.88 | 3,199.55 | 0.1412 |
| From scratch | **0.1537** | **0.1740** | **630.95** | **2,515.36** | **0.5161** |

## All 23 scenarios

Each cell is `macro F1 / micro F1; macro MAE / macro RMSE` (ppm). Drift rows distinguish polynomial degree; all scenarios use the same test cohort.

| Scenario | PLSR transmittance | PLSR absorbance | Pretrained frozen | From scratch |
|---|---|---|---|---|
| Clean | 0.148/0.156; 990.1/3671.7 | 0.141/0.145; 987.8/3679.9 | 0.102/0.104; 796.9/3199.6 | 0.154/0.174; 631.0/2515.4 |
| Noise SNR 500 | 0.148/0.156; 990.1/3671.8 | 0.141/0.145; 988.3/3692.5 | 0.101/0.104; 796.9/3199.6 | 0.152/0.171; 633.4/2518.3 |
| Noise SNR 1000 | 0.148/0.156; 990.1/3671.7 | 0.141/0.145; 987.8/3678.2 | 0.102/0.104; 796.8/3199.5 | 0.153/0.173; 631.4/2516.2 |
| Noise SNR 2000 | 0.148/0.156; 990.1/3671.7 | 0.141/0.145; 987.8/3677.6 | 0.102/0.104; 796.9/3199.6 | 0.154/0.174; 631.1/2515.3 |
| Noise SNR 3000 | 0.148/0.156; 990.1/3671.7 | 0.141/0.145; 987.6/3672.1 | 0.102/0.104; 796.9/3199.6 | 0.154/0.174; 631.0/2515.6 |
| Drift amplitude 0.01, degree 1 | 0.148/0.155; 990.3/3672.1 | 0.140/0.144; 988.9/3697.9 | 0.101/0.104; 799.5/3202.2 | 0.152/0.174; 635.4/2528.9 |
| Drift amplitude 0.03, degree 1 | 0.140/0.151; 990.8/3673.1 | 0.128/0.138; 993.3/3736.1 | 0.097/0.102; 819.7/3224.4 | 0.143/0.173; 664.5/2609.2 |
| Drift amplitude 0.05, degree 1 | 0.128/0.144; 992.0/3676.2 | 0.117/0.131; 1002.6/3803.7 | 0.093/0.100; 850.5/3261.6 | 0.130/0.174; 741.1/2737.0 |
| Drift amplitude 0.01, degree 2 | 0.147/0.155; 990.2/3671.8 | 0.139/0.144; 988.5/3683.2 | 0.101/0.104; 800.2/3203.3 | 0.152/0.173; 635.4/2527.1 |
| Drift amplitude 0.03, degree 2 | 0.137/0.150; 991.1/3674.4 | 0.126/0.137; 996.2/3756.5 | 0.097/0.102; 824.3/3230.3 | 0.141/0.171; 673.2/2616.1 |
| Drift amplitude 0.05, degree 2 | 0.125/0.141; 992.4/3676.8 | 0.116/0.130; 1009.4/3840.7 | 0.092/0.100; 864.3/3275.4 | 0.125/0.171; 778.8/2782.9 |
| Drift amplitude 0.01, degree 3 | 0.147/0.155; 990.1/3672.2 | 0.139/0.144; 988.7/3690.6 | 0.101/0.104; 800.4/3203.6 | 0.152/0.173; 636.3/2528.1 |
| Drift amplitude 0.03, degree 3 | 0.135/0.148; 991.3/3674.0 | 0.125/0.136; 997.9/3769.6 | 0.096/0.102; 828.7/3234.7 | 0.138/0.170; 680.8/2618.8 |
| Drift amplitude 0.05, degree 3 | 0.122/0.139; 992.8/3681.3 | 0.113/0.128; 1011.6/3851.8 | 0.092/0.100; 867.2/3277.4 | 0.122/0.170; 814.9/2814.7 |
| Shift -3 channels | 0.092/0.134; 996.9/3726.7 | 0.087/0.130; 1495.0/4398.1 | 0.090/0.100; 882.5/3203.0 | 0.069/0.124; 3638.6/5499.4 |
| Shift -2 channels | 0.115/0.142; 1002.5/3751.6 | 0.107/0.136; 1373.3/4311.2 | 0.096/0.104; 823.0/3184.5 | 0.098/0.185; 2228.8/4067.0 |
| Shift -1 channel | 0.137/0.151; 977.4/3690.3 | 0.130/0.141; 1089.3/3949.3 | 0.101/0.105; 796.6/3186.9 | 0.131/0.167; 790.5/2666.4 |
| Shift +1 channel | 0.136/0.151; 991.3/3647.3 | 0.129/0.137; 1045.9/3795.8 | 0.097/0.100; 806.9/3208.5 | 0.099/0.205; 1498.3/3334.7 |
| Shift +2 channels | 0.107/0.138; 1001.9/3627.5 | 0.104/0.131; 1126.9/3954.5 | 0.089/0.089; 823.2/3218.5 | 0.066/0.134; 4373.3/6489.7 |
| Shift +3 channels | 0.066/0.082; 1015.3/3642.9 | 0.067/0.092; 1030.3/3713.9 | 0.080/0.085; 849.1/3217.9 | 0.052/0.125; 5836.4/8035.8 |
| Channel dropout 5% | 0.147/0.155; 975.2/3646.2 | 0.139/0.144; 974.1/3657.1 | 0.099/0.103; 804.0/3213.0 | 0.151/0.172; 644.5/2548.7 |
| Channel dropout 10% | 0.145/0.155; 960.1/3615.5 | 0.137/0.144; 960.6/3630.2 | 0.097/0.101; 810.6/3228.6 | 0.147/0.170; 656.3/2574.5 |
| Channel dropout 20% | 0.141/0.154; 933.2/3564.0 | 0.133/0.143; 936.3/3583.2 | 0.093/0.100; 826.1/3262.3 | 0.141/0.167; 688.6/2652.1 |

## Robustness averages and worst cases

Robustness averages below are unweighted averages over the 22 perturbed scenarios, excluding clean. The worst-case column gives the lowest detection macro F1, lowest micro F1, and highest regression errors; each metric's worst scenario can differ.

| Method | Mean macro/micro F1 | Mean macro MAE/RMSE (ppm) | Worst macro F1 | Worst micro F1 | Worst MAE (ppm) | Worst RMSE (ppm) |
|---|---:|---:|---|---|---|---|
| PLSR — transmittance | 0.1322 / 0.1466 | 987.96 / 3,666.86 | 0.0661, shift +3 | 0.0823, shift +3 | 1,015.30, shift +3 | 3,751.63, shift -2 |
| PLSR — absorbance | 0.1246 / 0.1368 | 1,043.66 / 3,797.45 | 0.0669, shift +3 | 0.0921, shift +3 | 1,494.98, shift -3 | 4,398.07, shift -3 |
| Pretrained frozen | 0.0964 / 0.1010 | 821.10 / 3,219.74 | 0.0801, shift +3 | 0.0855, shift +3 | 882.46, shift -3 | 3,277.42, drift 0.05 degree 3 |
| From scratch | 0.1282 / 0.1678 | 1,324.66 / 3,258.93 | 0.0521, shift +3 | 0.1243, shift -3 | 5,836.45, shift +3 | 8,035.75, shift +3 |

## Which perturbations hurt most

- **Detection:** Signed wavenumber shifts are the clearest degradation for all four methods. A +3-channel shift is the lowest macro-F1 scenario for each; it also gives the lowest micro F1 for both PLSR models and the pretrained model. From-scratch micro F1 is lowest at -3.
- **Regression:** Wavenumber shifts dominate for both PLSR representations and from-scratch; the +3 shift causes a particularly large from-scratch error increase. For the frozen-pretrained model, shifts have the largest mean MAE increase by perturbation family, while the single worst RMSE occurs with degree-3 drift at amplitude 0.05.
- **Drift and model sensitivity:** Higher-amplitude drift progressively degrades detection and concentration results, especially for from-scratch and the absorbance PLSR. Gaussian noise has little effect at the tested SNR values.
- **Dropout:** The reported macro MAE/RMSE often improve as dropout rises, but this should not be read as a general robustness gain; it may reflect the specific test distribution and model outputs under missing channels.

## Per-gas clean-test highlights

Detection entries give the weakest and strongest F1 gas for each method, with precision and recall. Concentration entries give the lowest and highest MAE gases and the lowest/highest R² gases; support is the number of usable ppm-labeled test rows for that gas.

| Method | Weakest detection gas (F1; P/R) | Strongest detection gas (F1; P/R) | Lowest MAE gas | Highest MAE gas | Lowest / highest R² gas |
|---|---|---|---|---|---|
| PLSR — transmittance | SulfurTrioxide_SO3 (0.0678; 0.0431/0.1590) | CarbonDioxide_CO2 (0.9960; 0.9940/0.9980) | CarbonDioxide_CO2: 21.55 ppm | Water_H2O: 13,813.02 ppm | Acetaldehyde_C2H4O: -58.43 / Acrylonitrile_C3H3N: 0.737 |
| PLSR — absorbance | HydrogenSulfide_H2S (0.0688; 0.0371/0.4803) | CarbonDioxide_CO2 (0.9949; 0.9926/0.9972) | CarbonDioxide_CO2: 21.55 ppm | Water_H2O: 13,406.17 ppm | CarbonDioxide_CO2: -168.19 / Acrylonitrile_C3H3N: 0.740 |
| Pretrained frozen | Arsine_ASH3 (0.0674; 0.0349/0.9595) | Freon_F113 (0.9483; 0.9891/0.9107) | CarbonDioxide_CO2: 19.17 ppm | Hydrogen_H2: 7,085.52 ppm | HydrogenFluoride_HF: -1.770 / Water_H2O: 0.875 |
| From scratch | Cyanogen_NCCN (0.0726; 0.0416/0.2855) | CarbonDioxide_CO2 (0.9856; 0.9864/0.9848) | TrihydrogenCation_H3: 13.69 ppm | Hydrogen_H2: 6,839.88 ppm | NitrousAcid_HONO: -1.457 / Water_H2O: 0.860 |

The regression errors are strongly scale-dependent: Water and Hydrogen have much larger ppm errors than many other gases. Macro-averaging gives every gas equal weight, while micro- or pooled-sample error would be dominated by high-support/high-concentration gases. Several per-gas R² values are negative, despite a positive overall mean for the neural models.

## Does from-scratch consistently beat PLSR?

No. It wins on clean-test aggregate metrics and on many, but not all, scenario comparisons. Across all 23 scenarios, from-scratch beats:

| Comparator | Macro F1 | Micro F1 | Lower MAE | Lower RMSE |
|---|---:|---:|---:|---:|
| PLSR — transmittance | 14/23 | 21/23 | 18/23 | 19/23 |
| PLSR — absorbance | 18/23 | 22/23 | 18/23 | 20/23 |

Its large regression failures under wavenumber shifts mean the clean/aggregate advantage does not imply uniformly stronger robustness. It also does not consistently lead detection macro F1 under perturbation.

## Aggregation verification and interpretation notes

- The clean, noise, channel-dropout, and wavenumber-shift summary metrics were independently recomputed from per-gas TP/FP/FN and regression rows. Maximum absolute differences were at floating-point roundoff (below `1e-12`); the reported formulas match the CSVs.
- Drift has 3 polynomial degrees at each of 3 amplitudes, but `per_gas_metrics.csv` does **not** contain a `drift_degree` column. It therefore has 972 rows per method/task for drift (three degree scenarios combined by identical distortion/amplitude keys), so per-gas drift rows cannot be reliably associated with a specific degree. `comparison_summary.csv` does include `drift_degree` and is the appropriate source for the degree-specific table above. This is an output-schema limitation, not a change to the saved CSVs in this audit.
- All four methods have 108 detection and 108 regression rows, and the summary reports 108 common training-supported and 108 evaluated concentration classes. Concentration test eligibility is identical across methods for a gas/scenario.
- Concentration metrics are computed only where the dataset supplies a usable ppm label for that gas, with ODS-containing rows excluded. They are not an all-test-row mixture estimate and do not score unlabelled/absent gases as zero. Interpret them as performance on ppm-labeled gas observations.
- Macro MAE/RMSE are equal-weight averages of per-gas values, not pooled row-level errors. The reported mean R² averages only per-gas R² values considered computable; individual negative R² values can be hidden by that average.
- The result is one saved test evaluation with validation-selected thresholds, not a repeated-seed estimate. No confidence intervals or significance tests are present.
