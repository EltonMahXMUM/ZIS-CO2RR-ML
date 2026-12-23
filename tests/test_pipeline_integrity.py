"""Automated integrity tests for dataset hygiene, fold isolation, SHAP replay, and metrics."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RELEASE_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = RELEASE_ROOT / "data" / "curated"
RESULTS_DIR = RELEASE_ROOT / "results"

BANNED = {
    "modifier_d_orbital_interface_index",
    "vacancy_interface_synergy",
    "dual_redox_protocol_index",
    "candidate_series_scaled",
    "candidate_series_scaled_sq",
    "candidate_series_distance_to_mid",
    "candidate_series_rank",
}


def test_no_banned_columns_in_curated_tables():
    for fname in (
        "cohort_277_eligible_mass_rate.csv",
        "cohort_209_scope_supported_clean.csv",
        "cohort_97_matched_control_clean.csv",
    ):
        df = pd.read_csv(CURATED_DIR / fname)
        assert not (set(df.columns) & BANNED), f"Banned column found in {fname}"


def test_no_zero_encoded_missing_loadings_or_mismatches():
    d97 = pd.read_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv")
    miss_l = d97["candidate_loading_fraction"].isna()
    assert d97.loc[miss_l, "loading_weighted_en_mismatch_clean"].isna().all()
    miss_en = d97["modifier_magpie_mean_electronegativity"].isna()
    assert d97.loc[miss_en, "zis_electronegativity_mismatch"].isna().all()
    assert d97.loc[miss_en, "zis_covalent_radius_mismatch"].isna().all()

    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    non_prist = d209["is_pristine_or_host_control"].fillna(0) != 1.0
    miss_l209 = d209["loading_fraction_clean"].isna() & non_prist
    assert d209.loc[miss_l209, "loading_weighted_en_mismatch_clean"].isna().all()
    miss_en209 = d209["modifier_magpie_mean_electronegativity"].isna() & non_prist
    assert d209.loc[miss_en209, "zis_electronegativity_mismatch"].isna().all()


def test_zero_paper_leakage_in_saved_lpo_models():
    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    for sub_dir in ("task1a_abs_lpo", "task1b_centered_lpo"):
        fold_dir = RESULTS_DIR / "saved_models" / sub_dir
        joblibs = sorted(fold_dir.glob("*.joblib"))
        assert len(joblibs) >= 5, f"Missing saved folds in {sub_dir}"
        for jf in joblibs:
            b = joblib.load(jf)
            tr_papers = set(d209.iloc[b["train_idx"]]["paper_group"])
            te_papers = set(d209.iloc[b["test_idx"]]["paper_group"])
            assert tr_papers.isdisjoint(te_papers), f"DOI leakage in {jf.name}"


def test_exact_shap_replay_and_additivity():
    rep_path = RESULTS_DIR / "shap" / "shap_replay_verification.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    checks = rep["exact_replay_checks"]
    assert len(checks) >= 4
    for chk in checks:
        assert chk["n_replay_exceeding_1e6"] == 0, f"Replay mismatch in {chk}"
        assert chk["max_replay_abs_diff"] < 1e-6, f"Replay diff too large in {chk}"
        assert chk["max_additivity_abs_diff"] < 1e-4, f"Additivity diff too large in {chk}"


def test_grey_safe_shap_color_separation():
    for fname in (
        "task1b_209_centered_lpo_ExtraTrees_shap_top15_all_points.csv",
        "task2a_97_within_paper_ExtraTrees_shap_top15_all_points.csv",
    ):
        df = pd.read_csv(RESULTS_DIR / "shap" / fname)
        cat_rows = df[df["feature_is_categorical"] == 1]
        if len(cat_rows):
            assert (cat_rows["is_grey_point"] == 1).all()
            assert cat_rows["color_value_0_to_1"].isna().all()
        miss_num = df[(df["feature_is_categorical"] == 0) & (df["raw_value_num"].isna())]
        if len(miss_num):
            assert (miss_num["is_grey_point"] == 1).all()
            assert miss_num["color_value_0_to_1"].isna().all()


def test_unseen_paper_ranking_beats_random_significantly():
    stats = json.loads((RESULTS_DIR / "modeling" / "task1b_bootstrap_permutation_tests.json").read_text(encoding="utf-8"))
    et = stats["ExtraTrees"]["identical_protocol_series"]
    assert et["bootstrap_95ci"]["pairwise_acc"]["mean"] > 0.60
    assert et["permutation_null"]["pairwise_acc"]["p_value"] < 0.01
    assert et["permutation_null"]["spearman_rho"]["p_value"] < 0.01


def test_modified_only_ranking_and_ad_calibration():
    adv = json.loads((RESULTS_DIR / "advanced" / "advanced_diagnostics_summary.json").read_text(encoding="utf-8"))
    mod_et = adv["modified_only_and_ranker"]["modified_only_inference"]["ExtraTrees"]
    assert mod_et["macro_rho_p"] < 0.01
    assert mod_et["pairwise_acc_p"] < 0.01
    assert mod_et["pairwise_acc_ci95"][0] > 0.50
    ad = adv["applicability_domain_and_uncertainty"]
    assert ad["spearman_ad_dist5_vs_abs_err"] > 0.25
    assert ad["p_ad_dist5_vs_abs_err"] < 0.001
    tiers = ad["pairwise_z_calibration"]
    assert tiers[-1]["pairwise_acc_pct"] > tiers[0]["pairwise_acc_pct"] + 15.0


def test_second_order_shap_interactions_and_mechanisms():
    mech = json.loads(
        (RESULTS_DIR / "catalytic_mechanisms" / "catalytic_mechanisms_summary.json").read_text(encoding="utf-8")
    )
    so = mech["second_order_shap"]
    assert so["sum_identity_max_err"] < 1e-12
    assert 80.0 < so["pct_material_x_material"] < 82.0
    assert 18.0 < so["pct_material_x_protocol"] < 20.5
    assert so["pct_protocol_x_protocol"] == 0.0

    partners = mech["partner_class_hierarchy"]
    assert partners["Metal sulfide / chalcogenide partner"]["paper_balanced_y_cen"] > 0.30
    assert partners["Physical mixture"]["paper_balanced_y_cen"] < 0.0

    sv = mech["sulfur_vacancy_modified"]
    assert (
        sv["with_sulfur_vacancy"]["paper_balanced_y_cen"]
        > sv["without_sulfur_vacancy"]["paper_balanced_y_cen"] + 0.10
    )

    gaps = mech["regime_strategy_gaps"]
    liq_gap = gaps["Mediator-free liquid / slurry"]["hj_minus_pristine_gap"]
    vap_gap = gaps["Donor-free gas-solid H2O vapor"]["hj_minus_pristine_gap"]
    co_gap = gaps["MeCN/TEOA + [Co(bpy)3]2+"]["hj_minus_pristine_gap"]
    assert liq_gap > vap_gap > co_gap > 0.0

    evb = mech["evb_oxidation_subset"]
    assert evb["n_records"] == 16
    assert evb["spearman_rho"] > 0.50
    assert evb["p_value"] < 0.05


def test_physics_enhanced_lpo_upgrades():
    pe = json.loads(
        (RESULTS_DIR / "physics_enhanced" / "physics_enhanced_summary.json").read_text(encoding="utf-8")
    )
    t1 = pe["task1b_physics_enhanced"]

    null_m = t1["Protocol_only_neg_control"]
    assert 0.48 <= null_m["metrics_5x5"]["macro_pairwise_acc"] <= 0.53
    assert null_m["boot_perm_rep1_all"]["permutation_null"]["pairwise_acc"]["p_value"] > 0.10

    q4 = t1["PhysET_Mat_Prot_QDiff4_yserz"]
    assert q4["metrics_5x5"]["macro_pairwise_acc"] >= 0.70
    assert q4["metrics_5x5"]["macro_ndcg_at_3"] >= 0.78
    assert q4["metrics_5x5"]["best_in_top3_rate"] >= 0.745
    assert q4["metrics_5x5"]["mod_macro_pairwise_acc"] >= 0.59
    assert q4["boot_perm_rep1_all"]["permutation_null"]["pairwise_acc"]["p_value"] <= 0.005
    assert q4["z_gating_cumulative"][1]["pairwise_acc_5x5_pct"] >= 80.0
    assert q4["z_gating_cumulative"][5]["pairwise_acc_5x5_pct"] >= 85.0
    assert q4["ad_5nn_spearman_rho"] > 0.35
    assert q4["ad_5nn_p_value"] < 1e-6

    mo = t1["PhysET_Mat_Only_yserz"]
    assert mo["metrics_5x5"]["macro_ndcg_at_3"] >= 0.79
    assert mo["metrics_5x5"]["median_spearman_rho"] >= 0.70

    dr = pe["task2b_diminishing_returns_corr"]
    assert dr["all_97"]["pearson_r"] < -0.40 and dr["all_97"]["pearson_p"] < 1e-4

    t2 = {r["model"]: r for r in pe["task2b_physics_enhanced"]}
    med = t2["Baseline_TrainMedianDelta"]
    hub = t2["Huber_Compact_Ctrl"]
    xgb = t2["XGB_L1_Compact_Ctrl"]
    bl = t2["Blend_Huber_XGB_L1_50_50"]
    assert hub["phys_r2_all"] > med["phys_r2_all"] + 0.10
    assert hub["phys_r2_94"] > 0.64
    assert xgb["dy_r2_all"] > 0.10
    assert xgb["dy_r2_94"] > 0.02
    assert xgb["log_r2_94"] > 0.75
    assert bl["dy_r2_all"] > 0.0 and bl["phys_r2_all"] > med["phys_r2_all"]

