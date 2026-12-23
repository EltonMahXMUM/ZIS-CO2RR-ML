# Figure CSV Quick-Import Guide

All CSVs in `Main_Figures/`, `Supporting_Figures/`, and `Tables/` are plot-ready exports for standard scientific plotting tools (e.g., Python/matplotlib, R/ggplot2, or spreadsheet software). See `00_START_HERE_Figure_file_index.csv` for the complete file map.

## Key Plotting Notes

1. **Consistent Algorithm Names & Explicit Fit-Line Legends (`Fig05_*`)**:
   - Use exact names matching the main-text tables: `ExtraTrees`, `SVR`, `Random Forest`, `XGBoost`, `Histogram Boosting`, `MLP`, `Ridge`, `KNN`.
   - Import `Main_Figures/Fig05_FitLines_TrainFit_TestFit_All8Models.csv` and set legend text directly from `Legend_Label` (`Train fit` and `Test fit`), replacing any auto-generated column short-names (`B`, `D`).
   - Plot `Test_Is_ZeroControl_CdIn2S4 == 1` (3 triangles) as a separate symbol series so the high-leverage zero-control paper (`P0060`) is visually distinct from the 94 nonzero-control formulations.

2. **Grey-Safe Exact-Replay SHAP (`Fig6a_*`, `Fig6b_*`, `FigS3_*`, `FigS4_*`)**:
   - **Never** assign a continuous Low-to-High colormap to nominal categorical features (`Modifier family`, `Reaction protocol`, `Modification strategy`, `Morphology`, `Series coordinate basis`) or missing values.
   - Instead, plot **two overlaid scatter layers** on the same axes:
     1. **Bottom layer (Grey)**: import `*_SHAP_Grey_Categorical_Missing_Layer.csv`, plot `Y = y_jittered` vs. `X = shap_value` using a uniform neutral grey (`#9A9A9A`).
     2. **Top layer (Colored)**: import `*_SHAP_Numeric_Colored_Layer.csv`, plot `Y = y_jittered` vs. `X = shap_value`, map symbol fill color to `color_value_0_to_1` (`0 = 5th pct`, `1 = 95th pct`, blue-to-red diverging palette).
   - Set horizontal axis tick labels from `Display_Label` at `Y_pos` in `*_SHAP_Importance.csv`.

3. **Pre-Computed Correlation Heatmaps (`Fig03b_*`, `FigS02_*`)**:
   - `*_r.csv` files already contain pairwise-complete Pearson/Spearman `r` values — import directly as a heatmap/matrix (`-1` to `+1`), and use `*_n.csv` for cell pair-count labels. Do **not** re-run a correlation tool on an already-computed `r` matrix. Blank cells mean insufficient pairs or zero variance, never zero correlation.

4. **Zhang et al. (2024) Source-Clustering t-SNE / PCA (`Fig02cd_*`)**:
   - Plot `tsne_2` vs. `tsne_1` (or `pc2` vs. `pc1`) twice side by side: color Panel (a) by `activity_transformed` (`ln(1 + CO rate)`), and color Panel (b) by `source_paper_id` (`1..57`).
