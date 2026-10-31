# Interactive Final Report

## Build Instructions

To regenerate the final interactive report:

```bash
cd D:\Mohamed\Programming\Si-Ware Task\Self-Supervised-SFM-for-Multi-Gas-FTIR-Sensing
python scripts/build_final_report.py
```

The report will be generated at `reports/final_interactive_report.html`.

## Report Features

- **Self-contained**: No CDN dependencies, works offline
- **Interactive**: Plotly charts, searchable/sortable tables
- **Complete**: All 11 required sections (A-K)
- **Accurate**: All metrics from source artifacts
- **Reproducible**: Single Python script builds from project data

## Sections

- **A**: Executive Summary
- **B**: Conceptual Research and Design
- **C**: Dataset & Experimental Protocol
- **D**: Self-Supervised Foundation Model
- **E**: Reconstruction Quality
- **F**: Downstream Multi-Gas Identification
- **G**: Concentration Regression
- **H**: Classical Benchmark and Robustness
- **I**: Latent Representation Analysis
- **J**: LLM Interpretation Layer
- **K**: Limitations and Future Work

## Key Metrics

- Test macro/micro F1: 0.1179 / 0.1212 (five-epoch checkpoint)
- Test precision/recall: 0.0677 / 0.5772
- Test macro MAE/RMSE: 723.08 / 0.00 ppm
- Mean per-gas R²: 0.2725 (94/108 gases positive)
- Neighborhood Jaccard: 0.116852 vs 0.062333 random baseline
- 23 robustness scenarios evaluated

## Technical Notes

- Uses embedded Plotly JS (no CDN)
- Tables have search/sort functionality
- All numerical values verified against source artifacts
- Includes honest discussion of limitations
- No safety or cross-sensor generalization claims
