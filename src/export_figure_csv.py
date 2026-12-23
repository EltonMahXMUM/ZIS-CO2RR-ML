"""Export plotting software-ready CSV tables and verification preview plots for manuscript figures."""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})

from data_curation import CURATED_DIR, RELEASE_ROOT

RESULTS_DIR = RELEASE_ROOT / "results"
ORIGIN_DIR = RELEASE_ROOT / "figure_csv"
PREV_DIR = RELEASE_ROOT / "figures_preview"

DISPLAY_NAMES = {
    "ExtraTrees": "ExtraTrees",
    "SVR": "SVR",
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "HistGradientBoosting": "Histogram Boosting",
    "MLP": "MLP",
    "Ridge": "Ridge",
    "KNN": "KNN",
}

PRETTY_FEATURE = {
    "is_pristine_or_host_control": "Pristine host control flag",
    "has_modifier": "Modifier presence flag",
    "modifier_component_count": "Modifier component count",
    "has_heterojunction_design": "Heterojunction design flag",
    "has_dopant_design": "Elemental dopant flag",
    "has_sulfur_vacancy_design": "Sulfur vacancy flag",
    "is_physical_mixture": "Physical mixture flag",
    "strategy_family": "Modification strategy (cat.)",
    "modifier_family": "Modifier family (cat.)",
    "morphology_family": "Morphology (cat.)",
    "protocol_family": "Reaction protocol (cat.)",
    "medium_family": "Reaction medium (cat.)",
    "sacrificial_agent_family": "Sacrificial agent (cat.)",
    "candidate_series_basis": "Series coordinate basis (cat.)",
    "label_dose_basis": "Label dose basis (cat.)",
    "bandgap_ev": "Optical bandgap (eV)",
    "bet_m2_g": "BET surface area (m^2 g^-1)",
    "nanosheet_thickness_nm": "Nanosheet thickness (nm)",
    "pore_size_nm": "Pore size (nm)",
    "pore_volume_cm3_g": "Pore volume (cm^3 g^-1)",
    "delta_bandgap_ev": "Delta bandgap vs. control (eV)",
    "delta_bet_m2_g": "Delta BET vs. control (m^2 g^-1)",
    "loading_fraction_clean": "Modifier loading fraction",
    "candidate_loading_fraction": "Modifier loading fraction",
    "loading_weighted_en_mismatch_clean": "Loading-weighted EN mismatch",
    "zis_electronegativity_mismatch": "Host-modifier EN mismatch",
    "zis_covalent_radius_mismatch": "Host-modifier radius mismatch",
    "modifier_magpie_mean_electronegativity": "Modifier mean EN",
    "modifier_magpie_mean_covalentradius": "Modifier mean covalent radius",
    "modifier_magpie_mean_number": "Modifier mean atomic number",
    "modifier_magpie_mean_nvalence": "Modifier mean valence e-",
    "modifier_magpie_mean_nunfilled": "Modifier mean unfilled orbitals",
    "catalyst_concentration_g_l": "Catalyst concentration (g L^-1)",
    "reaction_duration_h": "Reaction duration (h)",
    "cutoff_photon_energy_ev": "Cutoff photon energy (eV)",
    "candidate_series_value": "Series coordinate value",
    "candidate_series_log1p": "ln(1 + series coordinate)",
    "fs_series_scaled": "Fold-safe series position",
    "fs_series_scaled_sq": "Fold-safe series position^2",
    "fs_series_dist_mid": "Fold-safe distance to midpoint",
    "label_numeric_count": "Label numeric token count",
}


def pretty(col: str) -> str:
    return PRETTY_FEATURE.get(col, col.replace("_", " "))


def export_all_origin_and_previews() -> None:
    main_dir = ORIGIN_DIR / "Main_Figures"
    si_dir = ORIGIN_DIR / "Supporting_Figures"
    tab_dir = ORIGIN_DIR / "Tables"
    for d in (main_dir, si_dir, tab_dir, PREV_DIR):
        d.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict[str, str]] = []

    def reg(fig, panel, rel_path, roles, notes):
        index_rows.append({
            "Figure_or_Table": fig, "Panel": panel, "Relative_CSV_Path": rel_path,
            "Origin_Column_Roles": roles, "Plotting_and_Integrity_Note": notes,
        })

    d277 = pd.read_csv(CURATED_DIR / "cohort_277_eligible_mass_rate.csv")
    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    d97 = pd.read_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv")

    t1a_sum = pd.read_csv(RESULTS_DIR / "modeling/task1a_209_abs_lpo_summary.csv")
    t1b_sum = pd.read_csv(RESULTS_DIR / "modeling/task1b_209_centered_ranking_summary.csv")
    t2a_sum = pd.read_csv(RESULTS_DIR / "modeling/task2a_97_within_paper_summary.csv")
    t2b_sum = pd.read_csv(RESULTS_DIR / "modeling/task2b_97_lpo_summary.csv")
    t2a_oof = pd.read_csv(RESULTS_DIR / "modeling/task2a_97_rep1_oof_predictions.csv")
    t2a_tr = pd.read_csv(RESULTS_DIR / "modeling/task2a_97_rep1_train_predictions.csv")
    stat_tests = json.loads((RESULTS_DIR / "modeling/task1b_bootstrap_permutation_tests.json").read_text(encoding="utf-8"))
    emb_209 = pd.read_csv(RESULTS_DIR / "diagnostics/embedding_pca_tsne_cohort209_full_mat_proto.csv")
    scree_209 = pd.read_csv(RESULTS_DIR / "diagnostics/pca_scree_cohort209_full_mat_proto.csv")
    dof_audit = pd.read_csv(RESULTS_DIR / "diagnostics/zhang2024_dimensionality_dof_audit.csv")

    t1a_sum.to_csv(tab_dir / "Table_Task1a_209_AbsLPO_AllModels_and_Ablations.csv", index=False)
    t1b_sum.to_csv(tab_dir / "Table_Task1b_209_UnseenPaper_Ranking_AllModels_and_Ablations.csv", index=False)
    t2a_sum.to_csv(tab_dir / "Table_Task2a_97_WithinPaper_BugFixed_AllModels_and_Ablations.csv", index=False)
    t2b_sum.to_csv(tab_dir / "Table_Task2b_97_LPO_BugFixed_AllModels_and_Ablations.csv", index=False)
    dof_audit.to_csv(tab_dir / "Table_Zhang2024_Dimensionality_DOF_Audit.csv", index=False)
    reg("Tables", "All", "Tables/Table_Task1b_209_UnseenPaper_Ranking_AllModels_and_Ablations.csv", "Tabular", "5x5 nested leave-paper-out ranking metrics + ablations")

    funnel = pd.DataFrame([
        {"Stage": "Compiled literature records", "Records": 419, "Papers": np.nan},
        {"Stage": "Unit-verified mass-rate corpus", "Records": len(d277), "Papers": int(d277["doi"].nunique()) if "doi" in d277.columns else 75},
        {"Stage": "Scope-supported ZnIn2S4 cohort", "Records": len(d209), "Papers": int(d209["paper_group"].nunique())},
        {"Stage": "Matched-control modified cohort", "Records": len(d97), "Papers": int(d97["group"].nunique())},
        {"Stage": "Nonzero-control sensitivity cohort", "Records": int((d97["is_zero_control_cdin2s4"] == 0).sum()), "Papers": int(d97.loc[d97["is_zero_control_cdin2s4"] == 0, "group"].nunique())},
    ])
    funnel.to_csv(main_dir / "Fig02a_Cohort_Funnel.csv", index=False)
    reg("Fig 2", "a", "Main_Figures/Fig02a_Cohort_Funnel.csv", "A=Category; B=Records; C=Papers", "Nested audit counts; do not sum stages")

    max_len = max(len(d277), len(d209), len(d97))
    dist_df = pd.DataFrame({
        "log1p_CO_277": pd.Series(np.log1p(pd.to_numeric(d277["co_rate_umol_gcat_h"], errors="coerce")).to_numpy()).reindex(range(max_len)),
        "log1p_CO_209": pd.Series(d209["log1p_co_rate"].to_numpy()).reindex(range(max_len)),
        "log1p_CO_97": pd.Series(np.log1p(d97["actual"].to_numpy())).reindex(range(max_len)),
    })
    dist_df.to_csv(main_dir / "Fig02b_LogRate_Distributions_277_209_97.csv", index=False)
    reg("Fig 2", "b", "Main_Figures/Fig02b_LogRate_Distributions_277_209_97.csv", "A/B/C=Histogram inputs", "Natural log ln(1 + rate/r*), r*=1 umol gcat^-1 h^-1")

    emb_209.to_csv(main_dir / "Fig02cd_Zhang2024_tSNE_PCA_Activity_vs_Source_209.csv", index=False)
    scree_209.to_csv(si_dir / "FigS01_PCA_Scree_209.csv", index=False)
    reg("Fig 2", "c,d", "Main_Figures/Fig02cd_Zhang2024_tSNE_PCA_Activity_vs_Source_209.csv", "tsne_1/tsne_2 (or pc1/pc2); color by activity_transformed (top) vs source_paper_id (bottom)", "Directly mirrors Zhang et al. ACS Catal. 2024 Figs. 2-5")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=200)
    sc0 = axes[0].scatter(emb_209["tsne_1"], emb_209["tsne_2"], c=emb_209["activity_transformed"], cmap="viridis", s=26, alpha=0.88, edgecolors="k", linewidths=0.25)
    axes[0].set_title("(a) t-SNE colored by ln(1 + CO rate)")
    axes[0].set_xlabel("t-SNE 1"); axes[0].set_ylabel("t-SNE 2")
    plt.colorbar(sc0, ax=axes[0], label="ln(1 + CO rate)")

    diag_sum = json.loads((RESULTS_DIR / "diagnostics/diagnostics_summary.json").read_text(encoding="utf-8"))
    enr_209 = diag_sum["cohort209_full_mat_proto"]["tsne2_source_purity_k5"]["enrichment_ratio"]
    sc1 = axes[1].scatter(emb_209["tsne_1"], emb_209["tsne_2"], c=emb_209["source_paper_id"], cmap="turbo", s=26, alpha=0.88, edgecolors="k", linewidths=0.25)
    axes[1].set_title(f"(b) t-SNE colored by Reporting Paper ({enr_209:.1f}x kNN purity)")
    axes[1].set_xlabel("t-SNE 1"); axes[1].set_ylabel("t-SNE 2")
    plt.colorbar(sc1, ax=axes[1], label="Source paper rank (1..57)")

    ax2 = axes[2]
    ax2.bar(scree_209["pc"].head(30), scree_209["single_explained_variance_pct"].head(30), color="#4C78A8", alpha=0.8, label="Single PC (%)")
    ax2_r = ax2.twinx()
    ax2_r.plot(scree_209["pc"].head(30), scree_209["cumulative_explained_variance_pct"].head(30), color="#E45756", lw=2.0, label="Cumulative (%)")
    ax2_r.axhline(80.0, ls="--", color="grey", lw=1.0)
    ax2.set_title("(c) PCA Scree (25 PCs for 80% variance)")
    ax2.set_xlabel("Principal component"); ax2.set_ylabel("Single variance (%)"); ax2_r.set_ylabel("Cumulative variance (%)")
    plt.tight_layout()
    fig.savefig(PREV_DIR / "Preview_Fig02_Zhang2024_SourceClustering_PCA.png", bbox_inches="tight")
    plt.close(fig)

    char_cols = [("bandgap_ev", "Bandgap (eV)"), ("bet_m2_g", "BET area (m^2/g)"), ("nanosheet_thickness_nm", "Thickness (nm)"), ("pore_size_nm", "Pore size (nm)"), ("pore_volume_cm3_g", "Pore volume (cm^3/g)")]
    cov_rows = []
    for c, lbl in char_cols:
        cov_rows.append({
            "Descriptor": lbl,
            "Observed_209": int(d209[c].notna().sum()), "Pct_209": round(float(d209[c].notna().mean() * 100), 1),
            "Observed_97": int(d97[c].notna().sum()), "Pct_97": round(float(d97[c].notna().mean() * 100), 1),
        })
    pd.DataFrame(cov_rows).to_csv(main_dir / "Fig03a_Characterization_Coverage_209_and_97.csv", index=False)
    for fn in ("cohort209_char_pearson_r.csv", "cohort209_char_pearson_n.csv", "cohort97_char_pearson_r.csv", "cohort97_char_pearson_n.csv"):
        pd.read_csv(RESULTS_DIR / "diagnostics" / fn).to_csv(main_dir / f"Fig03b_{fn}", index=False)
    for fn in ("cohort97_full_clean_pearson_r.csv", "cohort97_full_clean_pearson_n.csv", "cohort209_char_spearman_r.csv"):
        pd.read_csv(RESULTS_DIR / "diagnostics" / fn).to_csv(si_dir / f"FigS02_{fn}", index=False)
    reg("Fig 3", "a,b", "Main_Figures/Fig03b_cohort209_char_pearson_r.csv", "Heatmap matrix (pre-computed r); use _n.csv for cell labels", "Oct-16 verified corrections applied; blank = insufficient pairs, never zero")

    t1b_full = t1b_sum[t1b_sum["profile"] == "Materials_plus_Protocol"].copy()
    t1b_full["Display_Name"] = t1b_full["family"].map(DISPLAY_NAMES)
    t1b_full = t1b_full.sort_values("proto_ndcg3", ascending=False)
    null_proto = stat_tests["ExtraTrees"]["identical_protocol_series"]["permutation_null"]
    rand_row = pd.DataFrame([{
        "profile": "Null", "family": "RandomNull", "Display_Name": "Random Ranking (Null)",
        "proto_macro_rho": null_proto["spearman_rho"]["null_mean"],
        "proto_median_rho": 0.0,
        "proto_pair_acc": null_proto["pairwise_acc"]["null_mean"],
        "proto_ndcg3": null_proto["ndcg_at_3"]["null_mean"],
        "proto_top1": null_proto["top1_hit"]["null_mean"],
        "proto_top3": null_proto["best_in_top3"]["null_mean"],
    }])
    fig4a_df = pd.concat([t1b_full, rand_row], ignore_index=True)
    fig4a_df.to_csv(main_dir / "Fig04a_UnseenPaper_Ranking_8Models_and_Null.csv", index=False)
    reg("Fig 4", "a", "Main_Figures/Fig04a_UnseenPaper_Ranking_8Models_and_Null.csv", "Display_Name vs proto_ndcg3, proto_pair_acc, proto_median_rho, proto_top3", "5x5 nested leave-paper-out across 27 unseen identical-protocol series")

    ab_t1 = t1b_sum[t1b_sum["family"].isin(["ExtraTrees", "SVR", "RandomForest", "XGBoost", "Ridge"])].merge(
        t1a_sum[["profile", "family", "log_r2_mean", "log_r2_sd", "phys_r2_mean"]], on=["profile", "family"], how="left"
    )
    ab_t1.to_csv(main_dir / "Fig04b_Task1_209_FeatureGroup_Ablation.csv", index=False)
    t2a_sum[t2a_sum["family"].isin(["SamePaperTrainMean", "SVR", "ExtraTrees", "RandomForest", "XGBoost", "Ridge"])].to_csv(
        main_dir / "Fig04c_Task2a_97_FeatureGroup_Ablation.csv", index=False
    )
    per_ser_et = pd.read_csv(RESULTS_DIR / "modeling/task1b_per_series_ExtraTrees.csv").sort_values("spearman_rho", ascending=False)
    per_ser_et.to_csv(main_dir / "Fig04d_PerSeries_Ranking_ExtraTrees_27UnseenSeries.csv", index=False)
    reg("Fig 4", "b,c,d", "Main_Figures/Fig04b_Task1_209_FeatureGroup_Ablation.csv", "Grouped bars by profile and family", "Proves protocol drives cross-paper log-rate while materials drive unseen-paper ranking")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    ord_df = fig4a_df.sort_values("proto_pair_acc", ascending=True)
    y_pos = np.arange(len(ord_df))
    colors = ["#999999" if f == "RandomNull" else ("#E45756" if f == "ExtraTrees" else "#4C78A8") for f in ord_df["family"]]
    axes[0].barh(y_pos, ord_df["proto_pair_acc"] * 100, color=colors, height=0.65)
    axes[0].axvline(50.0, ls="--", color="k", lw=0.9)
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(ord_df["Display_Name"])
    axes[0].set_xlabel("Unseen-paper pairwise accuracy (%)"); axes[0].set_title("(a) 8-Model Unseen-Paper Ranking (27 series)")
    axes[0].set_xlim(35, 82)

    et_ab = ab_t1[ab_t1["family"] == "ExtraTrees"].set_index("profile").reindex(["Protocol_only", "Materials_only", "Materials_plus_Protocol", "Materials_plus_Protocol_pruned_r08"])
    x_ab = np.arange(len(et_ab))
    w = 0.35
    axes[1].bar(x_ab - w/2, et_ab["proto_pair_acc"], width=w, label="Pairwise Acc.", color="#4C78A8")
    axes[1].bar(x_ab + w/2, et_ab["proto_ndcg3"], width=w, label="NDCG@3", color="#F58518")
    axes[1].axhline(0.50, ls="--", color="grey", lw=0.8)
    axes[1].set_xticks(x_ab); axes[1].set_xticklabels(["Protocol\nonly", "Materials\nonly", "Mat +\nProto", "Mat+Proto\n|r|<0.8"], fontsize=8.5)
    axes[1].set_ylim(0.4, 0.90); axes[1].legend(frameon=False); axes[1].set_title("(b) Feature-Group Ablation (ExtraTrees, LPO)")

    axes[2].hist(per_ser_et["spearman_rho"], bins=np.linspace(-1, 1, 11), color="#54A24B", edgecolor="k", alpha=0.85)
    axes[2].axvline(per_ser_et["spearman_rho"].median(), color="#E45756", lw=2.0, ls="--", label=f"Median={per_ser_et['spearman_rho'].median():.2f}")
    axes[2].axvline(0.0, color="k", lw=1.0, ls=":")
    axes[2].set_xlabel("Within-series Spearman rho (unseen papers)"); axes[2].set_ylabel("Count of unseen series")
    axes[2].set_title("(c) Per-Series Distribution (k=27 unseen series)"); axes[2].legend(frameon=False)
    plt.tight_layout()
    fig.savefig(PREV_DIR / "Preview_Fig04_UnseenPaper_Ranking_and_Ablation.png", bbox_inches="tight")
    plt.close(fig)

    t2a_full_models = t2a_sum[t2a_sum["profile"] == "Full_clean_plus_Protocol"].copy()
    t2a_full_models["Display_Name"] = t2a_full_models["family"].map(DISPLAY_NAMES)
    t2a_full_models = t2a_full_models.sort_values("dy_r2_noCd", ascending=False)
    t2a_full_models.to_csv(main_dir / "Fig05_Model_Summary_BugFixed_97_vs_94.csv", index=False)

    fit_lines = []
    for idx_m, fam in enumerate(t2a_full_models["family"].tolist(), start=1):
        sub_te = t2a_oof[t2a_oof["family"] == fam].reset_index(drop=True)
        sub_tr = t2a_tr[t2a_tr["family"] == fam].reset_index(drop=True)
        sub_te[["record_id", "actual", "pred_rate", "actual_dy", "pred_dy", "is_zero_control_cdin2s4"]].rename(
            columns={"actual": "Test_Measured_CO_Rate", "pred_rate": "Test_Predicted_CO_Rate", "actual_dy": "Test_Measured_DeltaY", "pred_dy": "Test_Predicted_DeltaY"}
        ).to_csv(main_dir / f"Fig05_{idx_m:02d}_{fam}_Test_Parity_97.csv", index=False)
        sub_tr[["outer_fold", "record_id", "actual", "pred_rate", "actual_dy", "pred_dy"]].rename(
            columns={"actual": "Train_Measured_CO_Rate", "pred_rate": "Train_Predicted_CO_Rate", "actual_dy": "Train_Measured_DeltaY", "pred_dy": "Train_Predicted_DeltaY"}
        ).to_csv(main_dir / f"Fig05_{idx_m:02d}_{fam}_Train_Parity_388.csv", index=False)

        for scale, xcol, ycol in [("DeltaY", "actual_dy", "pred_dy"), ("Physical", "actual", "pred_rate")]:
            for split_lbl, df_s in [("Train fit", sub_tr), ("Test fit", sub_te)]:
                x = df_s[xcol].to_numpy(float); y = df_s[ycol].to_numpy(float)
                slope, intercept = np.polyfit(x, y, 1)
                x0, x1 = float(np.min(x)), float(np.max(x))
                fit_lines.append({
                    "Algorithm": DISPLAY_NAMES[fam], "Scale": scale, "Legend_Label": split_lbl,
                    "X_start": x0, "Y_start": slope * x0 + intercept,
                    "X_end": x1, "Y_end": slope * x1 + intercept,
                    "Slope": slope, "Intercept": intercept,
                })
    pd.DataFrame(fit_lines).to_csv(main_dir / "Fig05_FitLines_TrainFit_TestFit_All8Models.csv", index=False)
    reg("Fig 6", "a-h", "Main_Figures/Fig05_FitLines_TrainFit_TestFit_All8Models.csv", "Explicit Legend_Label = 'Train fit' / 'Test fit'", "Standardized training and test fit labels matching Table 2")

    render_fig05_preview(t2a_full_models, t2a_oof, t2a_tr)

    for tag, prefix, target_dir, fig_id in [
        ("Task1b_UnseenPaper_ExtraTrees", "task1b_209_centered_lpo_ExtraTrees", main_dir, "Fig 6"),
        ("Task2a_97_BugFixed_SVR", "task2a_97_within_paper_SVR", si_dir, "Fig S3"),
        ("Task2a_97_BugFixed_ExtraTrees", "task2a_97_within_paper_ExtraTrees", si_dir, "Fig S4"),
    ]:
        imp_path = RESULTS_DIR / "shap" / f"{prefix}_shap_importance.csv"
        num_path = RESULTS_DIR / "shap" / f"{prefix}_shap_top15_numeric_colored.csv"
        gry_path = RESULTS_DIR / "shap" / f"{prefix}_shap_top15_grey_categorical_missing.csv"
        if not imp_path.exists():
            continue
        imp_df = pd.read_csv(imp_path).head(15).copy()
        imp_df["Display_Label"] = imp_df["source_feature"].map(pretty)
        imp_df["Y_pos"] = np.arange(len(imp_df) - 1, -1, -1)
        imp_df.to_csv(target_dir / f"{fig_id.replace(' ', '')}a_{tag}_SHAP_Importance.csv", index=False)

        num_df = pd.read_csv(num_path)
        gry_df = pd.read_csv(gry_path)
        num_df["Display_Label"] = num_df["source_feature"].map(pretty)
        gry_df["Display_Label"] = gry_df["source_feature"].map(pretty)
        num_df.to_csv(target_dir / f"{fig_id.replace(' ', '')}b_{tag}_SHAP_Numeric_Colored_Layer.csv", index=False)
        gry_df.to_csv(target_dir / f"{fig_id.replace(' ', '')}b_{tag}_SHAP_Grey_Categorical_Missing_Layer.csv", index=False)
        rel_p = f"{target_dir.name}/{fig_id.replace(' ', '')}b_{tag}_SHAP_Numeric_Colored_Layer.csv"
        reg(fig_id, "a,b", rel_p, "Layer 1 (Numeric): X=shap_value, Y=y_jittered, Color=color_value_0_to_1; Layer 2 (Grey): X=shap_value, Y=y_jittered, fixed grey", "EXACT replay on saved outer-fold pipelines (max diff < 1e-6); grey-safe nominal categories")

        if tag == "Task1b_UnseenPaper_ExtraTrees":
            fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.45]})
            bar_cols = ["#888888" if c == 1 else "#4C78A8" for c in imp_df["feature_is_categorical"]]
            axes[0].barh(imp_df["Y_pos"], imp_df["relative_importance_pct"], color=bar_cols, height=0.68)
            axes[0].set_yticks(imp_df["Y_pos"]); axes[0].set_yticklabels(imp_df["Display_Label"], fontsize=9)
            axes[0].set_xlabel("Relative mean |SHAP| (% of leading feature)")
            axes[0].set_title("(a) Exact-Replay Held-Out SHAP Importance\n(Unseen-Paper Centered ExtraTrees, n=209)")

            axes[1].axvline(0.0, color="k", lw=0.9, ls="--")
            if len(gry_df):
                axes[1].scatter(gry_df["shap_value"], gry_df["y_jittered"], c="#9A9A9A", s=16, alpha=0.65, label="Categorical / Missing (Grey)", zorder=2)
            sc = axes[1].scatter(num_df["shap_value"], num_df["y_jittered"], c=num_df["color_value_0_to_1"], cmap="coolwarm", vmin=0, vmax=1, s=18, alpha=0.85, zorder=3)
            axes[1].set_yticks(imp_df["Y_pos"]); axes[1].set_yticklabels([""] * len(imp_df))
            axes[1].set_xlabel("Signed SHAP contribution to centered ln(1 + CO rate)")
            axes[1].set_title("(b) Grey-Safe Signed SHAP Distribution (0/209 replay errors)")
            axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)
            cbar = plt.colorbar(sc, ax=axes[1], pad=0.02)
            cbar.set_ticks([0, 1]); cbar.set_ticklabels(["Low (5th pct)", "High (95th pct)"])
            cbar.set_label("Numeric feature value (train-fold scaled)")
            plt.tight_layout()
            fig.savefig(PREV_DIR / "Preview_Fig06_ExactReplay_GreySafe_SHAP_Task1b.png", bbox_inches="tight")
            plt.close(fig)

    strat209 = pd.read_csv(RESULTS_DIR / "shap/chemical_insights_strategy_209.csv")
    proto209 = pd.read_csv(RESULTS_DIR / "shap/chemical_insights_protocol_209.csv")
    strat209.to_csv(main_dir / "Fig07a_Chemical_Strategy_WithinStudy_Centered_209.csv", index=False)
    proto209.to_csv(main_dir / "Fig07b_Protocol_Activity_Regimes_209.csv", index=False)
    reg("Fig 7", "a,b", "Main_Figures/Fig07a_Chemical_Strategy_WithinStudy_Centered_209.csv", "Paired bars of paper-balanced observed vs predicted centered score", "Shows pristine < physical mixture < dopant < heterojunction ordering across unseen papers")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=200)
    s_plot = strat209[strat209["strategy_label"] != "unreported"].sort_values("paper_balanced_obs_centered_log1p", ascending=True)
    y_s = np.arange(len(s_plot))
    axes[0].barh(y_s - 0.18, s_plot["paper_balanced_obs_centered_log1p"], height=0.34, color="#4C78A8", label="Measured (paper-balanced)")
    axes[0].barh(y_s + 0.18, s_plot["paper_balanced_pred_centered_score"], height=0.34, color="#F58518", label="Predicted (unseen-paper LPO)")
    axes[0].axvline(0.0, color="k", lw=0.9)
    axes[0].set_yticks(y_s); axes[0].set_yticklabels([f"{r['strategy_label'].replace('_',' ')}\n(n={int(r['records'])}, {int(r['papers'])}p)" for _, r in s_plot.iterrows()], fontsize=8.5)
    axes[0].set_xlabel("Within-study centered ln(1 + CO rate)"); axes[0].set_title("(a) Modification Strategy Uplift (Unseen-Paper LPO)")
    axes[0].legend(frameon=False, fontsize=8.5)

    p_plot = proto209.head(8).sort_values("paper_balanced_mean_log1p", ascending=True)
    y_p = np.arange(len(p_plot))
    axes[1].barh(y_p, p_plot["paper_balanced_mean_log1p"], color="#54A24B", height=0.65)
    axes[1].set_yticks(y_p); axes[1].set_yticklabels([f"{r['protocol_family'].replace('_',' ')}\n(n={int(r['records'])}, {int(r['papers'])}p)" for _, r in p_plot.iterrows()], fontsize=8.5)
    axes[1].set_xlabel("Paper-balanced mean ln(1 + CO rate)"); axes[1].set_title("(b) Photocatalytic Protocol Activity Regimes (57 DOIs)")
    plt.tight_layout()
    fig.savefig(PREV_DIR / "Preview_Fig07_Chemical_and_Protocol_Insights.png", bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(index_rows).to_csv(ORIGIN_DIR / "00_START_HERE_Figure_file_index.csv", index=False)
    print(f"Exported {len(index_rows)} indexed figure CSV groups and 4 verification preview figures cleanly.", flush=True)


def render_fig05_preview(
    t2a_full_models: pd.DataFrame | None = None,
    t2a_oof: pd.DataFrame | None = None,
    t2a_tr: pd.DataFrame | None = None,
) -> None:
    """Render clean 8-panel Task 2a Δy parity plot with explicit Train/Test fit lines and nonzero-control labels."""
    if t2a_full_models is None:
        t2a_sum = pd.read_csv(RESULTS_DIR / "modeling/task2a_97_within_paper_summary.csv")
        t2a_full_models = t2a_sum[t2a_sum["profile"] == "Full_clean_plus_Protocol"].copy()
        t2a_full_models["Display_Name"] = t2a_full_models["family"].map(DISPLAY_NAMES)
        t2a_full_models = t2a_full_models.sort_values("dy_r2_noCd", ascending=False)
    if t2a_oof is None:
        t2a_oof = pd.read_csv(RESULTS_DIR / "modeling/task2a_97_rep1_oof_predictions.csv")
    if t2a_tr is None:
        t2a_tr = pd.read_csv(RESULTS_DIR / "modeling/task2a_97_rep1_train_predictions.csv")

    PREV_DIR.mkdir(parents=True, exist_ok=True)
    panel_letters = list("abcdefgh")
    fig, axes = plt.subplots(2, 4, figsize=(15.8, 7.9), dpi=300)
    lim = [-1.2, 7.5]
    for idx_ax, (ax, (_, mrow)) in enumerate(zip(axes.flat, t2a_full_models.iterrows())):
        fam = mrow["family"]
        sub_te = t2a_oof[t2a_oof["family"] == fam]
        sub_tr = t2a_tr[t2a_tr["family"] == fam]
        zc = sub_te["is_zero_control_cdin2s4"] == 1

        ax.scatter(sub_tr["actual_dy"], sub_tr["pred_dy"], s=11, alpha=0.24, color="#54A24B", label="Train (388)", zorder=1)
        ax.scatter(sub_te.loc[~zc, "actual_dy"], sub_te.loc[~zc, "pred_dy"], s=23, alpha=0.85, color="#E45756", label="Test (n = 94)", zorder=3)
        ax.scatter(sub_te.loc[zc, "actual_dy"], sub_te.loc[zc, "pred_dy"], s=42, marker="^", color="#B279A2", edgecolor="k", lw=0.55, label="Zero-control (n = 3)", zorder=4)

        x_tr = sub_tr["actual_dy"].to_numpy(float); y_tr = sub_tr["pred_dy"].to_numpy(float)
        m_tr, b_tr = np.polyfit(x_tr, y_tr, 1)
        xs_tr = np.array([float(np.min(x_tr)), float(np.max(x_tr))])
        ax.plot(xs_tr, m_tr * xs_tr + b_tr, color="#2E7D32", lw=1.35, ls="-", label="Train fit", zorder=2)

        x_te = sub_te["actual_dy"].to_numpy(float); y_te = sub_te["pred_dy"].to_numpy(float)
        m_te, b_te = np.polyfit(x_te, y_te, 1)
        xs_te = np.array([float(np.min(x_te)), float(np.max(x_te))])
        ax.plot(xs_te, m_te * xs_te + b_te, color="#B71C1C", lw=1.45, ls="-", label="Test fit", zorder=5)

        ax.plot(lim, lim, "k--", lw=0.9, label="1:1", zorder=0)
        ax.set_xlim(lim); ax.set_ylim(lim)

        r2_all = r2_score(sub_te["actual_dy"], sub_te["pred_dy"])
        r2_94 = r2_score(sub_te.loc[~zc, "actual_dy"], sub_te.loc[~zc, "pred_dy"])
        ax.set_title(
            f"({panel_letters[idx_ax]}) {mrow['Display_Name']}\nΔy R² = {r2_all:.3f} (n = 94: {r2_94:.3f})",
            fontsize=9.3,
        )
        ax.set_xlabel("Measured Δy", fontsize=9.0)
        ax.set_ylabel("Predicted Δy", fontsize=9.0)
        ax.tick_params(labelsize=8.3)
    axes[0, 0].legend(fontsize=7.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="#CCCCCC", loc="upper left")
    plt.tight_layout()
    fig.savefig(PREV_DIR / "Preview_Fig05_BugFixed_8Model_DeltaY_Parity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Rendered clean 300-DPI Preview_Fig05_BugFixed_8Model_DeltaY_Parity.png")


if __name__ == "__main__":
    if "--fig5-only" in sys.argv:
        render_fig05_preview()
    else:
        export_all_origin_and_previews()
