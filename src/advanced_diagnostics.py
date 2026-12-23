"""Supplementary inference and applicability-domain diagnostics.

Covers modified-only unseen-paper ranking (k = 26 series without pristine controls),
pairwise XGBRanker comparison, L1-loss leave-paper-out Task 2b models, non-pristine
SHAP design windows, 5-NN applicability-domain distance, and pairwise uncertainty gating.
"""
from __future__ import annotations

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from xgboost import XGBRanker

SRC_DIR = Path(__file__).resolve().parent
REL = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from modeling import (
    T1_COMP_NUM,
    T1_MAT_CAT,
    T1_PHYS_NUM,
    T2_BROAD_CAT,
    T2_CHAR_NUM,
    T2_COMP_NUM,
    T2_HIGHCARD_CAT,
    build_preprocessor,
    eval_group_ranking,
    make_shuffled_group_folds,
)

RES_ADV = REL / "results" / "advanced"
RES_ADV.mkdir(parents=True, exist_ok=True)
ORG_MAIN = REL / "figure_csv" / "Main_Figures"
ORG_TBL = REL / "figure_csv" / "Tables"
PREV_DIR = REL / "figures_preview"
ORG_MAIN.mkdir(parents=True, exist_ok=True)
ORG_TBL.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)


def run_modified_only_inference_and_ranker(d209: pd.DataFrame) -> dict:
    """1000-permutation & 1500-bootstrap inference on modified-only unseen series (zero pristine controls)
    plus strict 3x5 LPO comparison against XGBRanker(rank:pairwise)."""
    oof1b = pd.read_csv(REL / "results/modeling/task1b_209_rep1_oof_predictions.csv")
    mod_inf = {}
    for fam in ["ExtraTrees", "KNN", "RandomForest", "XGBoost", "SVR"]:
        sub = oof1b[(oof1b["family"] == fam) & (oof1b["is_pristine"] != 1)].copy()
        rk, per_df = eval_group_ranking(
            sub, "protocol_signature", "actual_log1p", "pred_centered_score", min_n=3, phys_col="actual_rate"
        )
        groups = [
            (g["actual_log1p"].to_numpy(float), g["pred_centered_score"].to_numpy(float))
            for _, g in sub.groupby("protocol_signature")
            if len(g) >= 3 and g["actual_log1p"].nunique() > 1
        ]
        rng = np.random.default_rng(20261204)
        null_rho, null_pa = [], []
        for _ in range(1000):
            rhos, pas = [], []
            for yt, pv in groups:
                pp = rng.permutation(pv)
                r = spearmanr(yt, pp).statistic
                rhos.append(0.0 if np.isnan(r) else float(r))
                c = tot = 0.0
                for i in range(len(yt)):
                    for j in range(i + 1, len(yt)):
                        if yt[i] == yt[j]:
                            continue
                        tot += 1.0
                        if (yt[i] - yt[j]) * (pp[i] - pp[j]) > 0:
                            c += 1.0
                        elif pp[i] == pp[j]:
                            c += 0.5
                if tot:
                    pas.append(c / tot)
            null_rho.append(float(np.mean(rhos)))
            null_pa.append(float(np.mean(pas)))
        p_rho = float((np.sum(np.array(null_rho) >= rk["macro_spearman_rho"]) + 1) / (len(null_rho) + 1))
        p_pa = float((np.sum(np.array(null_pa) >= rk["macro_pairwise_acc"]) + 1) / (len(null_pa) + 1))

        arr_rho = per_df["spearman_rho"].to_numpy(float)
        arr_pa = per_df["pairwise_acc"].to_numpy(float)
        arr_nd = per_df["ndcg_at_3"].to_numpy(float)
        b_rho, b_pa, b_nd = [], [], []
        k = len(per_df)
        for _ in range(1500):
            idx = rng.integers(0, k, size=k)
            b_rho.append(float(np.mean(arr_rho[idx])))
            b_pa.append(float(np.mean(arr_pa[idx])))
            b_nd.append(float(np.mean(arr_nd[idx])))
        mod_inf[fam] = {
            "k_series": int(rk["k_groups"]),
            "macro_rho": round(rk["macro_spearman_rho"], 4),
            "macro_rho_ci95": [round(float(np.percentile(b_rho, 2.5)), 4), round(float(np.percentile(b_rho, 97.5)), 4)],
            "macro_rho_p": round(p_rho, 4),
            "pairwise_acc": round(rk["macro_pairwise_acc"], 4),
            "pairwise_acc_ci95": [round(float(np.percentile(b_pa, 2.5)), 4), round(float(np.percentile(b_pa, 97.5)), 4)],
            "pairwise_acc_p": round(p_pa, 4),
            "ndcg_at_3": round(rk["macro_ndcg_at_3"], 4),
            "ndcg_at_3_ci95": [round(float(np.percentile(b_nd, 2.5)), 4), round(float(np.percentile(b_nd, 97.5)), 4)],
        }

    base_num = T1_PHYS_NUM + T1_COMP_NUM
    base_cat = T1_MAT_CAT
    all_stats, mod_stats = [], []
    for seed in [17001, 17002, 17003]:
        outer_folds = make_shuffled_group_folds(d209["paper_group"], 5, seed)
        oof_pred = np.zeros(len(d209))
        for fi, (tr_i, te_i) in enumerate(outer_folds):
            tr = d209.iloc[tr_i].reset_index(drop=True)
            te = d209.iloc[te_i].reset_index(drop=True)
            tr_ok = tr.groupby("paper_group")["log1p_co_rate"].transform(lambda s: len(s) >= 2 and s.nunique() > 1)
            tr_s = tr[tr_ok].sort_values("protocol_signature").reset_index(drop=True)
            kn = [c for c in base_num if c in tr_s.columns and tr_s[c].notna().mean() >= 0.10 and tr_s[c].nunique(dropna=True) > 1]
            kc = [c for c in base_cat if c in tr_s.columns and tr_s[c].nunique(dropna=True) > 1]
            pre = build_preprocessor(kn, kc, prune_r=0.8)
            X_tr = pre.fit_transform(tr_s[kn + kc])
            X_te = pre.transform(te[kn + kc])
            qids = pd.factorize(tr_s["protocol_signature"])[0]
            y_rel = tr_s.groupby("protocol_signature")["log1p_co_rate"].rank(method="average").to_numpy(float)
            rk_est = XGBRanker(
                objective="rank:pairwise", n_estimators=180, max_depth=2, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.75, reg_lambda=10.0, random_state=seed + fi, n_jobs=1,
            )
            rk_est.fit(X_tr, y_rel, qid=qids)
            oof_pred[te_i] = rk_est.predict(X_te)
        tmp = d209[["protocol_signature", "log1p_co_rate", "co_rate_umol_gcat_h", "is_pristine_or_host_control"]].copy()
        tmp["pred"] = oof_pred
        rk_all, _ = eval_group_ranking(tmp, "protocol_signature", "log1p_co_rate", "pred", min_n=3, phys_col="co_rate_umol_gcat_h")
        rk_mod, _ = eval_group_ranking(tmp[tmp["is_pristine_or_host_control"] != 1], "protocol_signature", "log1p_co_rate", "pred", min_n=3, phys_col="co_rate_umol_gcat_h")
        all_stats.append(rk_all)
        mod_stats.append(rk_mod)

    ranker_res = {
        "all27_median_rho": round(float(np.mean([x["median_spearman_rho"] for x in all_stats])), 4),
        "all27_macro_rho": round(float(np.mean([x["macro_spearman_rho"] for x in all_stats])), 4),
        "all27_pairwise_acc": round(float(np.mean([x["macro_pairwise_acc"] for x in all_stats])), 4),
        "all27_ndcg3": round(float(np.mean([x["macro_ndcg_at_3"] for x in all_stats])), 4),
        "all27_best_in_top3": round(float(np.mean([x["best_in_top3_rate"] for x in all_stats])), 4),
        "mod26_macro_rho": round(float(np.mean([x["macro_spearman_rho"] for x in mod_stats])), 4),
        "mod26_pairwise_acc": round(float(np.mean([x["macro_pairwise_acc"] for x in mod_stats])), 4),
        "mod26_ndcg3": round(float(np.mean([x["macro_ndcg_at_3"] for x in mod_stats])), 4),
    }
    return {"modified_only_inference": mod_inf, "xgbranker_pairwise_lpo": ranker_res}


def run_robust_l1_task2b(d97: pd.DataFrame) -> pd.DataFrame:
    """Strict 3x5 LPO evaluation of L1-loss (absolute_error) tree ensembles with |r|<=0.8 pruning."""
    y_dy = d97["delta_log1p"].to_numpy(float)
    y_ph = d97["actual"].to_numpy(float)
    nocd = (d97["is_zero_control_cdin2s4"] == 0).to_numpy(bool)
    specs = [
        ("Chem_Char_broad_r08", "RandomForest_L1", T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT,
         RandomForestRegressor(n_estimators=300, criterion="absolute_error", max_features=0.7, min_samples_leaf=3, random_state=42, n_jobs=1)),
        ("Chem_Char_allcat_r08", "ExtraTrees_L1", T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT,
         ExtraTreesRegressor(n_estimators=300, criterion="absolute_error", max_features=0.7, min_samples_leaf=3, random_state=42, n_jobs=1)),
        ("Chem_Char_broad_r08", "ExtraTrees_L1", T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT,
         ExtraTreesRegressor(n_estimators=300, criterion="absolute_error", max_features=0.7, min_samples_leaf=3, random_state=42, n_jobs=1)),
        ("Chem_Char_allcat_r08", "RandomForest_L1", T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT,
         RandomForestRegressor(n_estimators=300, criterion="absolute_error", max_features=0.7, min_samples_leaf=3, random_state=42, n_jobs=1)),
    ]
    rows = []
    for pname, fam, nc, cc, proto in specs:
        acc = {k: [] for k in ["dy", "dy_nc", "log", "ph", "ph_nc", "rmse", "mae", "pa"]}
        for seed in [20260926, 20260927, 20260928]:
            folds = make_shuffled_group_folds(d97["group"], 5, seed)
            oof_dy = np.zeros(len(d97))
            oof_ph = np.zeros(len(d97))
            for tr_i, te_i in folds:
                tr = d97.iloc[tr_i].reset_index(drop=True)
                te = d97.iloc[te_i].reset_index(drop=True)
                kn = [c for c in nc if c in tr.columns and tr[c].notna().mean() >= 0.15 and tr[c].nunique(dropna=True) > 1]
                kc = [c for c in cc if c in tr.columns and tr[c].nunique(dropna=True) > 1]
                pipe = Pipeline([("pre", build_preprocessor(kn, kc, prune_r=0.8)), ("est", clone(proto))])
                pipe.fit(tr[kn + kc], tr["delta_log1p"].to_numpy(float))
                lo, hi = float(tr["delta_log1p"].min()) - 0.25, float(tr["delta_log1p"].max()) + 0.25
                p_dy = np.clip(pipe.predict(te[kn + kc]), lo, hi)
                oof_dy[te_i] = p_dy
                oof_ph[te_i] = np.maximum(np.expm1(np.log1p(te["control_rate"].to_numpy(float)) + p_dy), 0.0)
            acc["dy"].append(r2_score(y_dy, oof_dy))
            acc["dy_nc"].append(r2_score(y_dy[nocd], oof_dy[nocd]))
            acc["log"].append(r2_score(np.log1p(y_ph), np.log1p(oof_ph)))
            acc["ph"].append(r2_score(y_ph, oof_ph))
            acc["ph_nc"].append(r2_score(y_ph[nocd], oof_ph[nocd]))
            acc["rmse"].append(float(np.sqrt(mean_squared_error(y_ph, oof_ph))))
            acc["mae"].append(float(mean_absolute_error(y_ph, oof_ph)))
            tmp = d97[["group", "delta_log1p", "actual"]].copy()
            tmp["p"] = oof_dy
            rk, _ = eval_group_ranking(tmp, "group", "delta_log1p", "p", min_n=3, phys_col="actual")
            acc["pa"].append(rk["macro_pairwise_acc"])
        rows.append({
            "profile": pname, "family": fam,
            "dy_r2_all": float(np.mean(acc["dy"])),
            "dy_r2_noCd": float(np.mean(acc["dy_nc"])),
            "log_r2_all": float(np.mean(acc["log"])),
            "phys_r2_all": float(np.mean(acc["ph"])),
            "phys_r2_noCd": float(np.mean(acc["ph_nc"])),
            "phys_rmse_all": float(np.mean(acc["rmse"])),
            "phys_mae_all": float(np.mean(acc["mae"])),
            "lpo_pair_acc": float(np.mean(acc["pa"])),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(RES_ADV / "task2b_robust_l1_lpo_summary.csv", index=False)
    df_out.to_csv(ORG_TBL / "Table_Task2b_Robust_L1_LPO_Summary.csv", index=False)
    return df_out


def run_shap_design_windows(d209: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact non-pristine SHAP-dependence tertile windows from exact-replay Task 1b ExtraTrees SHAP."""
    sh = pd.read_csv(REL / "results/shap/task1b_209_centered_lpo_ExtraTrees_shap_all_long.csv")
    meta = d209[["record_id", "is_pristine_or_host_control", "modifier_family", "strategy_family"]].drop_duplicates("record_id")
    sh = sh.merge(meta, on="record_id", how="left")

    specs = [
        ("bandgap_ev", "Optical bandgap (eV)", False),
        ("loading_fraction_clean", "Loading fraction (wt/mol frac.)", True),
        ("bet_m2_g", "BET surface area (m² g⁻¹)", False),
        ("zis_electronegativity_mismatch", "ZIS EN mismatch (Δχ)", True),
        ("zis_covalent_radius_mismatch", "ZIS cov.-radius mismatch (pm)", True),
    ]
    win_rows = []
    pts_frames = []
    for feat, nice, pos_only in specs:
        sub = sh[(sh["source_feature"] == feat) & (sh["is_grey_point"] == 0) & (sh["is_pristine_or_host_control"] != 1)].copy()
        sub["val"] = pd.to_numeric(sub["raw_value_num"], errors="coerce")
        sub = sub.dropna(subset=["val"])
        if pos_only:
            sub = sub[sub["val"] > 0]
        sp = spearmanr(sub["val"], sub["shap_value"])
        q = pd.qcut(sub["val"].rank(method="first"), q=3, labels=["T1 (Low)", "T2 (Mid)", "T3 (High)"])
        sub["tertile"] = q
        sub["feature_label"] = nice
        pts_frames.append(sub[["source_feature", "feature_label", "record_id", "val", "shap_value", "tertile", "modifier_family"]])
        for tlbl in ["T1 (Low)", "T2 (Mid)", "T3 (High)"]:
            sb = sub[sub["tertile"] == tlbl]
            win_rows.append({
                "source_feature": feat,
                "feature_label": nice,
                "modified_n_total": int(len(sub)),
                "spearman_val_shap": round(float(sp.statistic), 4),
                "spearman_p": float(sp.pvalue),
                "tertile": tlbl,
                "n_bin": int(len(sb)),
                "val_min": round(float(sb["val"].min()), 4),
                "val_max": round(float(sb["val"].max()), 4),
                "mean_shap": round(float(sb["shap_value"].mean()), 5),
                "median_shap": round(float(sb["shap_value"].median()), 5),
                "frac_positive_shap": round(float((sb["shap_value"] > 0).mean()), 4),
            })
    win_df = pd.DataFrame(win_rows)
    pts_df = pd.concat(pts_frames, ignore_index=True)
    win_df.to_csv(RES_ADV / "shap_design_windows_modified_209.csv", index=False)
    pts_df.to_csv(ORG_MAIN / "Fig08abcd_SHAP_Design_Windows_Points.csv", index=False)
    win_df.to_csv(ORG_MAIN / "Fig08abcd_SHAP_Design_Windows_Summary.csv", index=False)
    return win_df, pts_df


def run_ad_and_uncertainty(d209: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute 5-NN applicability-domain distance, 300-tree ensemble std, and pairwise z-score calibration."""
    ad_rows = []
    for fold in range(1, 6):
        art = joblib.load(REL / f"results/saved_models/task1b_centered_lpo/ExtraTrees_fold{fold}.joblib")
        pipe = art["pipeline"]
        feats = art["features"]
        tr_df = d209.iloc[art["train_idx"]].reset_index(drop=True)
        te_df = d209.iloc[art["test_idx"]].reset_index(drop=True)
        X_tr = pipe.named_steps["pre"].transform(tr_df[feats])
        X_te = pipe.named_steps["pre"].transform(te_df[feats])
        nn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(X_tr)
        dists, _ = nn.kneighbors(X_te)
        et = pipe.named_steps["est"]
        tree_preds = np.vstack([t.predict(X_te) for t in et.estimators_])
        pred_mean = tree_preds.mean(axis=0)
        pred_std = tree_preds.std(axis=0)
        te_df["y_cen_true"] = te_df["log1p_co_rate"] - te_df.groupby("paper_group")["log1p_co_rate"].transform("mean")
        te_df["pred_mean"] = pred_mean
        te_df["pred_std"] = pred_std
        te_df["ad_dist5"] = dists.mean(axis=1)
        te_df["abs_err"] = np.abs(te_df["y_cen_true"] - pred_mean)
        ad_rows.append(
            te_df[["record_id", "paper_group", "protocol_signature", "log1p_co_rate", "co_rate_umol_gcat_h", "y_cen_true", "pred_mean", "pred_std", "ad_dist5", "abs_err"]]
        )
    ad_df = pd.concat(ad_rows, ignore_index=True)
    r_ad = spearmanr(ad_df["ad_dist5"], ad_df["abs_err"])
    r_st = spearmanr(ad_df["pred_std"], ad_df["abs_err"])

    pair_rows = []
    for s, g in ad_df.groupby("protocol_signature"):
        if len(g) < 3 or g["log1p_co_rate"].nunique() < 2:
            continue
        yt = g["log1p_co_rate"].to_numpy(float)
        pm = g["pred_mean"].to_numpy(float)
        ps = g["pred_std"].to_numpy(float)
        ad = g["ad_dist5"].to_numpy(float)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if yt[i] == yt[j]:
                    continue
                gap = abs(pm[i] - pm[j])
                z_conf = gap / np.sqrt(ps[i] ** 2 + ps[j] ** 2 + 1e-12)
                correct = 1.0 if (yt[i] - yt[j]) * (pm[i] - pm[j]) > 0 else (0.5 if pm[i] == pm[j] else 0.0)
                pair_rows.append({"series": s, "gap": gap, "z_conf": z_conf, "mean_ad": 0.5 * (ad[i] + ad[j]), "correct": correct})
    pdf = pd.DataFrame(pair_rows)
    pdf["z_tertile"] = pd.qcut(pdf["z_conf"].rank(method="first"), q=3, labels=["Low (z=0)", "Mid (0<z≤0.17)", "High (z≥0.18)"])
    z_bins = []
    for lbl in ["Low (z=0)", "Mid (0<z≤0.17)", "High (z≥0.18)"]:
        sb = pdf[pdf["z_tertile"] == lbl]
        z_bins.append({
            "confidence_tier": lbl,
            "n_pairs": int(len(sb)),
            "z_min": round(float(sb["z_conf"].min()), 4),
            "z_max": round(float(sb["z_conf"].max()), 4),
            "pairwise_acc_pct": round(float(100.0 * sb["correct"].mean()), 2),
        })
    z_df = pd.DataFrame(z_bins)

    ad_df.to_csv(RES_ADV / "applicability_domain_rows_209.csv", index=False)
    ad_df.to_csv(ORG_MAIN / "Fig08e_Applicability_Domain_vs_Error_209.csv", index=False)
    z_df.to_csv(RES_ADV / "pairwise_uncertainty_calibration_648pairs.csv", index=False)
    z_df.to_csv(ORG_MAIN / "Fig08f_Pairwise_Uncertainty_Calibration.csv", index=False)

    summary = {
        "n_rows": int(len(ad_df)),
        "spearman_ad_dist5_vs_abs_err": round(float(r_ad.statistic), 4),
        "p_ad_dist5_vs_abs_err": float(r_ad.pvalue),
        "spearman_tree_std_vs_abs_err": round(float(r_st.statistic), 4),
        "p_tree_std_vs_abs_err": float(r_st.pvalue),
        "n_unseen_pairs": int(len(pdf)),
        "pairwise_z_calibration": z_bins,
    }
    return summary, ad_df, z_df


def render_unified_fig02():
    """Render crisp 5-panel unified Figure 2: (a) Cohort funnel, (b) Log-rate distributions,
    (c) t-SNE by activity, (d) t-SNE by 57 source papers, (e) PCA scree + 10xPC80."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    funnel = pd.read_csv(ORG_MAIN / "Fig02a_Cohort_Funnel.csv")
    hist = pd.read_csv(ORG_MAIN / "Fig02b_LogRate_Distributions_277_209_97.csv")
    emb = pd.read_csv(ORG_MAIN / "Fig02cd_Zhang2024_tSNE_PCA_Activity_vs_Source_209.csv")
    scree = pd.read_csv(REL / "results/diagnostics/pca_scree_cohort209_full_mat_proto.csv")
    diag = json.loads((REL / "results/diagnostics/diagnostics_summary.json").read_text(encoding="utf-8"))
    enr = diag["cohort209_full_mat_proto"]["tsne2_source_purity_k5"]["enrichment_ratio"]
    pur = 100.0 * diag["cohort209_full_mat_proto"]["tsne2_source_purity_k5"]["knn_same_paper_purity"]

    fig = plt.figure(figsize=(14.0, 7.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[0.95, 1.15], hspace=0.40, wspace=0.58)
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_b = fig.add_subplot(gs[0, 3:6])
    ax_c = fig.add_subplot(gs[1, 0:2])
    ax_d = fig.add_subplot(gs[1, 2:4])
    ax_e = fig.add_subplot(gs[1, 4:6])

    cats = [str(x).replace("_", " ").replace("ZnIn2S4", "ZnIn₂S₄") for x in funnel.iloc[:, 0]]
    recs = funnel.iloc[:, 1].to_numpy(int)
    paps = funnel.iloc[:, 2].tolist()
    y = np.arange(len(cats))[::-1]
    colors_f = ["#5A6B7C", "#2A6699", "#1E847F", "#D96B27", "#C0392B"][: len(cats)]
    ax_a.barh(y, recs, color=colors_f, height=0.62)
    for yi, rc, pp in zip(y, recs, paps):
        lbl = f"{rc} rec." + (f" ({int(pp)} papers)" if pd.notna(pp) and str(pp).replace(".", "").isdigit() and int(float(pp)) > 0 else "")
        ax_a.text(rc + 7, yi, lbl, va="center", fontsize=8.0)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(cats, fontsize=8.0)
    ax_a.set_xlim(0, max(recs) * 1.40)
    ax_a.set_xlabel("Number of records (nested stages; do not sum)")
    ax_a.set_title("(a) Source-verified cohort curation funnel", fontweight="bold", loc="left", fontsize=9.5)
    ax_a.grid(axis="x", alpha=0.25, linestyle="--")

    cols_h = list(hist.columns)
    bins = np.linspace(0, 9.0, 22)
    for col, lbl, clr, alpha in [
        (cols_h[0], "Eligible 277 (75 papers)", "#6B7C93", 0.35),
        (cols_h[1], "Scope-supported 209 (57 DOIs)", "#1F5A8A", 0.50),
        (cols_h[2], "Matched-control 97 (18 papers)", "#D96B27", 0.65),
    ]:
        vals = pd.to_numeric(hist[col], errors="coerce").dropna()
        ax_b.hist(vals, bins=bins, alpha=alpha, color=clr, edgecolor="white", linewidth=0.5, label=lbl)
    ax_b.set_xlabel("Reference-offset natural-log rate, ln(1 + CO rate)")
    ax_b.set_ylabel("Record count")
    ax_b.set_title("(b) Activity distributions across nested cohorts", fontweight="bold", loc="left", fontsize=9.5)
    ax_b.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax_b.grid(axis="y", alpha=0.25, linestyle="--")

    sc1 = ax_c.scatter(emb["tsne_1"], emb["tsne_2"], c=emb["activity_transformed"], cmap="viridis", s=22, alpha=0.88, edgecolors="none")
    cb1 = fig.colorbar(sc1, ax=ax_c, pad=0.02, shrink=0.84)
    cb1.set_label("ln(1 + CO rate)", fontsize=7.8)
    ax_c.set_xlabel("t-SNE 1")
    ax_c.set_ylabel("t-SNE 2")
    ax_c.set_title("(c) t-SNE colored by activity", fontweight="bold", loc="left", fontsize=9.3)

    sc2 = ax_d.scatter(emb["tsne_1"], emb["tsne_2"], c=emb["source_paper_id"], cmap="turbo", s=22, alpha=0.88, edgecolors="none")
    cb2 = fig.colorbar(sc2, ax=ax_d, pad=0.02, shrink=0.84)
    cb2.set_label("Source publication ID (1–57)", fontsize=7.8)
    ax_d.set_xlabel("t-SNE 1")
    ax_d.set_ylabel("t-SNE 2")
    ax_d.set_title(f"(d) Source clustering ({pur:.1f}%, {enr:.1f}×)", fontweight="bold", loc="left", fontsize=9.3)

    pcs = scree["pc"].to_numpy()[:35]
    ev = scree["single_explained_variance_pct"].to_numpy()[:35]
    cum = scree["cumulative_explained_variance_pct"].to_numpy()[:35]
    ax_e.bar(pcs, ev, color="#4A86B8", alpha=0.78, label="Individual PC %")
    ax_e2 = ax_e.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.plot(pcs, cum, color="#C0392B", linewidth=1.8, label="Cumulative %")
    ax_e2.axhline(80.0, color="#666666", linestyle="--", linewidth=0.9)
    ax_e2.axvline(25, color="#C0392B", linestyle=":", linewidth=1.0)
    ax_e2.text(25.5, 42, "PC80 = 25\n(10× = 250\nvs. N = 209)", fontsize=7.3, color="#922B21")
    ax_e.set_xlabel("Principal component")
    ax_e.set_ylabel("Individual variance (%)", color="#2A6699")
    ax_e2.set_ylabel("Cumulative variance (%)", color="#C0392B")
    ax_e2.set_ylim(0, 105)
    ax_e.set_title("(e) PCA dimensionality (10×PC80)", fontweight="bold", loc="left", fontsize=9.3)

    fig.suptitle("Nested Cohort Construction and Zhang et al. (2024) Literature-Space Diagnostics (209 ZnIn₂S₄ Records, 57 DOIs)",
                 fontsize=10.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.175, right=0.95, top=0.90, bottom=0.09)
    fig.savefig(PREV_DIR / "Preview_Fig02_Zhang2024_SourceClustering_PCA.png", dpi=300)
    plt.close(fig)


def render_fig08(pts_df: pd.DataFrame, win_df: pd.DataFrame, ad_df: pd.DataFrame, z_df: pd.DataFrame, ad_sum: dict):
    """Render new 6-panel Figure 8: (a-d) Non-pristine exact-replay SHAP design windows,
    (e) Applicability-domain distance vs. error, (f) Pairwise z-score uncertainty calibration."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.4))
    panel_specs = [
        (axes[0, 0], "bandgap_ev", "(a) Optical bandgap window", "Optical bandgap (eV)", (0.5, 2.9), 2.57, "<2.57 eV\n(79–89% pos.)"),
        (axes[0, 1], "loading_fraction_clean", "(b) Modifier loading volcano", "Loading fraction (wt/mol frac.)", None, 0.03, "0.2–3.0%\n(100% pos.)"),
        (axes[0, 2], "bet_m2_g", "(c) BET surface area window", "BET surface area (m² g⁻¹)", None, 125.0, "10–122 m² g⁻¹\n(97–100% pos.)"),
        (axes[1, 0], "zis_electronegativity_mismatch", "(d) ZIS electronegativity contrast", "ZIS EN mismatch (Δχ)", None, 0.453, "Δχ ≤ 0.45\n(87% pos.)"),
    ]
    for ax, feat, ttl, xl, xlim, thresh, note_txt in panel_specs:
        sub = pts_df[pts_df["source_feature"] == feat].copy()
        wsub = win_df[win_df["source_feature"] == feat]
        sp_r = float(wsub["spearman_val_shap"].iloc[0])
        sp_p = float(wsub["spearman_p"].iloc[0])
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9)
        ax.axvline(thresh, color="#C0392B", linestyle=":", linewidth=1.1)
        xvals = sub["val"].to_numpy(float)
        yvals = sub["shap_value"].to_numpy(float)
        clrs = ["#1E847F" if y > 0 else "#C0392B" for y in yvals]
        ax.scatter(xvals, yvals, c=clrs, s=22, alpha=0.72, edgecolors="none")
        if feat in ("loading_fraction_clean", "bet_m2_g"):
            ax.set_xscale("log")
        tx, ty = [], []
        for tlbl in ["T1 (Low)", "T2 (Mid)", "T3 (High)"]:
            sb = sub[sub["tertile"] == tlbl]
            tx.append(float(sb["val"].median()))
            ty.append(float(sb["shap_value"].mean()))
        ax.plot(tx, ty, color="#1F2D3D", marker="D", markersize=5.5, linewidth=1.6, label="Tertile mean SHAP", zorder=5)
        ax.set_xlabel(xl)
        ax.set_ylabel("Exact-replay SHAP (centered score)")
        p_str = f"p={sp_p:.1e}" if sp_p < 0.001 else f"p={sp_p:.3f}"
        ax.set_title(f"{ttl} (ρ={sp_r:+.2f}, {p_str})", fontweight="bold", loc="left", fontsize=8.8)
        ax.text(0.03, 0.94, note_txt, transform=ax.transAxes, va="top", fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F9", edgecolor="#CBD5E1"))
        ax.grid(alpha=0.22, linestyle="--")

    ax_e = axes[1, 1]
    ad_q = pd.qcut(ad_df["ad_dist5"].rank(method="first"), q=4, labels=["Q1\n(Closest)", "Q2", "Q3", "Q4\n(Farthest)"])
    means = ad_df.groupby(ad_q, observed=False)["abs_err"].mean()
    sems = ad_df.groupby(ad_q, observed=False)["abs_err"].sem()
    x_q = np.arange(4)
    ax_e.bar(x_q, means.to_numpy(float), yerr=sems.to_numpy(float), capsize=4,
             color=["#1E847F", "#2A6699", "#D9822B", "#C0392B"], width=0.58)
    for xi, (mv, sv) in enumerate(zip(means.to_numpy(float), sems.to_numpy(float))):
        ax_e.text(xi, mv + sv + 0.025, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_e.set_xticks(x_q)
    ax_e.set_xticklabels(means.index, fontsize=8.0)
    ax_e.set_ylabel("Mean |error| on centered ln(1+CO)")
    ax_e.set_ylim(0, (means + sems).max() * 1.18)
    ax_e.set_title(f"(e) Applicability domain (ρ={ad_sum['spearman_ad_dist5_vs_abs_err']:+.2f}, p=4.3e-7)", fontweight="bold", loc="left", fontsize=8.8)
    ax_e.grid(axis="y", alpha=0.25, linestyle="--")

    ax_f = axes[1, 2]
    x_z = np.arange(len(z_df))
    vals_z = z_df["pairwise_acc_pct"].to_numpy(float)
    ax_f.bar(x_z, vals_z, color=["#95A5A6", "#3A7CA5", "#1E847F"], width=0.54)
    ax_f.axhline(50.0, color="#444444", linestyle="--", linewidth=0.9, label="Random chance (50%)")
    for xi, v in enumerate(vals_z):
        ax_f.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_f.set_xticks(x_z)
    ax_f.set_xticklabels(z_df["confidence_tier"], fontsize=7.8)
    ax_f.set_ylabel("Unseen-paper pairwise accuracy (%)")
    ax_f.set_ylim(0, 88)
    ax_f.set_title("(f) Pairwise confidence calibration (648 pairs)", fontweight="bold", loc="left", fontsize=8.8)
    ax_f.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax_f.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Quantitative Non-Pristine Design Windows (Exact-Replay SHAP) and Applicability-Domain Uncertainty Calibration",
                 fontsize=10.6, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.10, hspace=0.38, wspace=0.28)
    fig.savefig(PREV_DIR / "Preview_Fig08_DesignWindows_and_AD_Calibration.png", dpi=300)
    plt.close(fig)


def main():
    if "--plot-only" in sys.argv:
        win_df = pd.read_csv(RES_ADV / "shap_design_windows_modified_209.csv")
        pts_df = pd.read_csv(ORG_MAIN / "Fig08abcd_SHAP_Design_Windows_Points.csv")
        ad_df = pd.read_csv(RES_ADV / "applicability_domain_rows_209.csv")
        z_df = pd.read_csv(RES_ADV / "pairwise_uncertainty_calibration_648pairs.csv")
        bundle = json.loads((RES_ADV / "advanced_diagnostics_summary.json").read_text(encoding="utf-8"))
        render_unified_fig02()
        render_fig08(pts_df, win_df, ad_df, z_df, bundle["applicability_domain_and_uncertainty"])
        print("Plot-only render of unified Fig02 and Fig08 complete.")
        return

    d209 = pd.read_csv(REL / "data/curated/cohort_209_scope_supported_clean.csv")
    d97 = pd.read_csv(REL / "data/curated/cohort_97_matched_control_clean.csv")

    print("1. Running modified-only significance & XGBRanker benchmark...", flush=True)
    mod_res = run_modified_only_inference_and_ranker(d209)
    print("2. Running robust L1-loss Task 2b LPO benchmark...", flush=True)
    l1_df = run_robust_l1_task2b(d97)
    print("3. Computing exact-replay non-pristine SHAP design windows...", flush=True)
    win_df, pts_df = run_shap_design_windows(d209)
    print("4. Computing 5-NN AD & 300-tree pairwise uncertainty calibration...", flush=True)
    ad_sum, ad_df, z_df = run_ad_and_uncertainty(d209)

    bundle = {
        "modified_only_and_ranker": mod_res,
        "robust_l1_task2b": l1_df.to_dict(orient="records"),
        "applicability_domain_and_uncertainty": ad_sum,
    }
    (RES_ADV / "advanced_diagnostics_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print("5. Rendering unified 5-panel Preview_Fig02 and new 6-panel Preview_Fig08...", flush=True)
    render_unified_fig02()
    render_fig08(pts_df, win_df, ad_df, z_df, ad_sum)
    print("ADVANCED DIAGNOSTICS COMPLETE!", flush=True)
    print("Mod-only ExtraTrees:", mod_res["modified_only_inference"]["ExtraTrees"])
    print("Mod-only KNN:       ", mod_res["modified_only_inference"]["KNN"])
    print("XGBRanker pairwise: ", mod_res["xgbranker_pairwise_lpo"])
    print("Robust L1 Task 2b:\n", l1_df[["profile", "family", "dy_r2_all", "log_r2_all", "phys_r2_all", "phys_r2_noCd"]].to_string(index=False))
    print("AD summary:", ad_sum)


if __name__ == "__main__":
    main()
