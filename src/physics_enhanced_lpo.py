"""Nested 5x5 leave-paper-out physics-informed ranking and control-coupled Task 2b models.

Implements within-series z-standardized targets with inverse-series-size weighting,
mechanistic catalyst features and query-relative contrasts, protocol-only negative
controls, pairwise z-score confidence gating, and control-coupled diminishing-returns
regression under strict fold-local preprocessing.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from catalytic_interactions import classify_partner_class
from data_curation import (
    T1_COMP_NUM,
    T1_MAT_CAT,
    T1_PHYS_NUM,
    T1_PROTO_CAT,
    T1_PROTO_NUM,
)
from modeling import (
    CollinearPruner,
    bootstrap_and_permutation_ranking,
    eval_group_ranking,
    make_shuffled_group_folds,
)

RELEASE_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = RELEASE_ROOT / "data" / "curated"
OUT_DIR = RELEASE_ROOT / "results" / "physics_enhanced"
ORIGIN_MAIN = RELEASE_ROOT / "origin_csv" / "Main_Figures"

SEEDS_5 = [17001, 17002, 17003, 17004, 17005]


def prepare_task1b_features(d209: pd.DataFrame) -> pd.DataFrame:
    df = d209.copy()
    df["series_key"] = df["paper_group"].astype(str) + "|" + df["protocol_signature"].astype(str)
    y_log = df["log1p_co_rate"].astype(float)
    df["y_cen"] = y_log - y_log.groupby(df["paper_group"]).transform("mean")

    df["partner_class"] = df.apply(classify_partner_class, axis=1)
    df["is_sulfide_partner"] = (df["partner_class"] == "Metal sulfide / chalcogenide partner").astype(float)
    df["is_bonded_hj"] = (
        (df["has_heterojunction_design"].fillna(0) == 1) & (df["is_physical_mixture"].fillna(0) == 0)
    ).astype(float)
    df["is_dual_hj_sv"] = (
        (df["is_bonded_hj"] == 1) & (df["has_sulfur_vacancy_design"].fillna(0) == 1)
    ).astype(float)
    df["log1p_bet"] = np.log1p(pd.to_numeric(df["bet_m2_g"], errors="coerce").clip(lower=0))
    df["log1p_loading"] = np.log1p(pd.to_numeric(df["loading_fraction_clean"], errors="coerce").clip(lower=0) * 100.0)

    for c in ("bandgap_ev", "bet_m2_g", "loading_fraction_clean", "zis_electronegativity_mismatch"):
        v = pd.to_numeric(df[c], errors="coerce")
        df[f"qdiff_{c}"] = v - v.groupby(df["series_key"]).transform("mean")
    return df


def _make_series_z_target(tr_df: pd.DataFrame, std_floor: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    y = tr_df["log1p_co_rate"].astype(float)
    mu = y.groupby(tr_df["series_key"]).transform("mean")
    sd = y.groupby(tr_df["series_key"]).transform("std").replace(0, np.nan).fillna(1.0)
    t = ((y - mu) / np.maximum(sd, std_floor)).to_numpy(float)
    w = (1.0 / tr_df.groupby("series_key")["series_key"].transform("count")).to_numpy(float)
    w = w / w.mean()
    return t, w


def _build_pre_t1(num_cols: list[str], cat_cols: list[str], prune_r: float = 0.8) -> Pipeline:
    trans = []
    if num_cols:
        trans.append((
            "num",
            Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("sc", RobustScaler(quantile_range=(10.0, 90.0))),
            ]),
            num_cols,
        ))
    if cat_cols:
        trans.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value="unreported")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=False)),
            ]),
            cat_cols,
        ))
    steps: list[tuple[str, Any]] = [("ct", ColumnTransformer(trans, remainder="drop"))]
    if prune_r is not None:
        steps.append(("col", CollinearPruner(threshold=prune_r)))
    return Pipeline(steps)


def run_nested_task1b_model(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    *,
    is_protocol_only: bool = False,
) -> dict[str, Any]:
    """Strict 5x5 outer LPO with inner 4-fold paper-grouped CV selecting ExtraTrees config."""
    inner_grid = [
        {"min_samples_leaf": 2, "max_features": 0.5, "std_floor": 0.25},
        {"min_samples_leaf": 2, "max_features": 0.6, "std_floor": 0.25},
        {"min_samples_leaf": 3, "max_features": 0.6, "std_floor": 0.25},
        {"min_samples_leaf": 2, "max_features": 0.6, "std_floor": 0.20},
    ]
    rep_all, rep_mod = [], []
    oofs, stds, ad_dists = [], [], []
    rep1_per_series = None

    for rep_i, seed in enumerate(SEEDS_5):
        folds = make_shuffled_group_folds(df["paper_group"], n_splits=5, seed=seed)
        oof = np.zeros(len(df), dtype=float)
        sd_arr = np.zeros(len(df), dtype=float)
        dist5 = np.zeros(len(df), dtype=float)

        for fold_i, (tr_idx, te_idx) in enumerate(folds):
            tr_df = df.iloc[tr_idx].reset_index(drop=True)
            te_df = df.iloc[te_idx].reset_index(drop=True)
            assert set(tr_df["paper_group"]).isdisjoint(set(te_df["paper_group"]))

            best_cfg = inner_grid[0]
            if not is_protocol_only:
                best_score = -1.0
                in_folds = make_shuffled_group_folds(tr_df["paper_group"], n_splits=4, seed=seed + 100 + fold_i)
                in_cache = []
                for itr, ival in in_folds:
                    itr_df, ival_df = tr_df.iloc[itr], tr_df.iloc[ival]
                    pre_i = _build_pre_t1(num_cols, cat_cols, prune_r=0.8)
                    Xi_tr = pre_i.fit_transform(itr_df[num_cols + cat_cols])
                    Xi_val = pre_i.transform(ival_df[num_cols + cat_cols])
                    in_cache.append((itr_df, ival, Xi_tr, Xi_val))
                ser_groups = [
                    (np.asarray(list(pos), dtype=int), tr_df["y_cen"].to_numpy(float)[list(pos)])
                    for _, pos in tr_df.groupby("series_key").groups.items()
                    if len(pos) >= 3 and len(np.unique(tr_df["y_cen"].to_numpy(float)[list(pos)])) >= 2
                ]
                for cfg in inner_grid:
                    in_oof = np.zeros(len(tr_df), dtype=float)
                    for itr_df, ival, Xi_tr, Xi_val in in_cache:
                        yi, wi = _make_series_z_target(itr_df, cfg["std_floor"])
                        et_i = ExtraTreesRegressor(
                            n_estimators=60,
                            min_samples_leaf=cfg["min_samples_leaf"],
                            max_features=cfg["max_features"],
                            random_state=seed + fold_i,
                            n_jobs=1,
                        )
                        et_i.fit(Xi_tr, yi, sample_weight=wi)
                        in_oof[ival] = et_i.predict(Xi_val)
                    p_accs = []
                    for pos, yv in ser_groups:
                        pv = in_oof[pos]
                        dy = yv[:, None] - yv[None, :]
                        dp = np.round(pv[:, None] - pv[None, :], 10)
                        tri = np.triu(np.ones_like(dy, dtype=bool), k=1) & (dy != 0)
                        if tri.any():
                            prod = dy[tri] * dp[tri]
                            p_accs.append(float(np.mean((prod > 0).astype(float) + 0.5 * (dp[tri] == 0).astype(float))))
                    sc = float(np.mean(p_accs)) if p_accs else 0.5
                    if sc > best_score:
                        best_score = sc
                        best_cfg = cfg

            y_tr, w_tr = _make_series_z_target(tr_df, best_cfg["std_floor"])
            pre = _build_pre_t1(num_cols, cat_cols, prune_r=0.8)
            X_tr = pre.fit_transform(tr_df[num_cols + cat_cols])
            X_te = pre.transform(te_df[num_cols + cat_cols])

            et = ExtraTreesRegressor(
                n_estimators=250,
                min_samples_leaf=best_cfg["min_samples_leaf"],
                max_features=best_cfg["max_features"],
                random_state=seed + fold_i,
                n_jobs=1,
            )
            et.fit(X_tr, y_tr, sample_weight=w_tr)
            oof[te_idx] = et.predict(X_te)
            preds_t = np.array([tree.predict(X_te) for tree in et.estimators_])
            sd_arr[te_idx] = preds_t.std(axis=0)

            nn = NearestNeighbors(n_neighbors=min(5, len(X_tr)), metric="euclidean").fit(X_tr)
            d_k, _ = nn.kneighbors(X_te)
            dist5[te_idx] = d_k.mean(axis=1)

        oofs.append(oof)
        stds.append(sd_arr)
        ad_dists.append(dist5)

        tmp = df[["series_key", "paper_group", "y_cen", "co_rate_umol_gcat_h", "is_pristine_or_host_control"]].copy()
        tmp["pred"] = oof
        mp, per_df = eval_group_ranking(tmp, "series_key", "y_cen", "pred", min_n=3, phys_col="co_rate_umol_gcat_h")
        tmp_mod = tmp[tmp["is_pristine_or_host_control"].fillna(0) == 0]
        mm, per_mod = eval_group_ranking(tmp_mod, "series_key", "y_cen", "pred", min_n=3, phys_col="co_rate_umol_gcat_h")
        rep_all.append(mp)
        rep_mod.append(mm)
        if rep_i == 0:
            rep1_per_series = per_df.copy()
            rep1_per_mod = per_mod.copy()

    keys_all = ("macro_spearman_rho", "median_spearman_rho", "macro_kendall_tau", "macro_pairwise_acc", "macro_ndcg_at_3", "top1_hit_rate", "best_in_top3_rate", "mean_top1_regret_log10")
    avg_all = {k: float(np.mean([m[k] for m in rep_all])) for k in keys_all}
    std_all = {f"{k}_sd": float(np.std([m[k] for m in rep_all], ddof=1)) for k in keys_all}
    keys_mod = ("macro_spearman_rho", "median_spearman_rho", "macro_pairwise_acc", "macro_ndcg_at_3", "best_in_top3_rate")
    avg_mod = {f"mod_{k}": float(np.mean([m[k] for m in rep_mod])) for k in keys_mod}

    n_p = 200 if is_protocol_only else 1000
    boot_perm_all = bootstrap_and_permutation_ranking(
        rep1_per_series, df, "series_key", "y_cen", n_boot=1500, n_perm=n_p, seed=20261210
    )
    df_mod = df[df["is_pristine_or_host_control"].fillna(0) == 0].copy()
    boot_perm_mod = bootstrap_and_permutation_ranking(
        rep1_per_mod, df_mod, "series_key", "y_cen", n_boot=1500, n_perm=n_p, seed=20261211
    )

    gating_rows = []
    for z_cut in (0.0, 0.15, 0.30, 0.50, 0.75, 1.00):
        accs_5, covs_5, n_kept_5 = [], [], []
        for oof, sd in zip(oofs, stds):
            z_l, ok_l = [], []
            for _, g in df.groupby("series_key"):
                if len(g) < 3:
                    continue
                idx = g.index.to_numpy()
                yv = g["y_cen"].to_numpy(float)
                pv, sv = oof[idx], sd[idx]
                for i in range(len(idx)):
                    for j in range(i + 1, len(idx)):
                        if yv[i] == yv[j]:
                            continue
                        zij = abs(pv[i] - pv[j]) / (np.sqrt(sv[i] ** 2 + sv[j] ** 2) + 1e-12)
                        ok = 1.0 if (yv[i] - yv[j]) * (pv[i] - pv[j]) > 0 else (0.5 if pv[i] == pv[j] else 0.0)
                        z_l.append(zij)
                        ok_l.append(ok)
            z_arr, ok_arr = np.array(z_l), np.array(ok_l)
            mask = z_arr >= z_cut
            accs_5.append(float(ok_arr[mask].mean()))
            covs_5.append(float(mask.mean()))
            n_kept_5.append(int(mask.sum()))
        gating_rows.append({
            "z_threshold": z_cut,
            "pairwise_acc_5x5_pct": round(100.0 * float(np.mean(accs_5)), 2),
            "pairwise_acc_rep1_pct": round(100.0 * float(accs_5[0]), 2),
            "coverage_5x5_pct": round(100.0 * float(np.mean(covs_5)), 2),
            "mean_pairs_kept": round(float(np.mean(n_kept_5)), 1),
            "total_unseen_pairs": len(z_l),
        })

    tier_defs = [
        ("Ties (z = 0)", lambda z: z <= 1e-12),
        ("Low/Mid (0 < z < 0.15)", lambda z: (z > 1e-12) & (z < 0.15)),
        ("High (z >= 0.15)", lambda z: z >= 0.15),
        ("Very High (z >= 0.30)", lambda z: z >= 0.30),
        ("Ultra High (z >= 1.00)", lambda z: z >= 1.00),
    ]
    tier_rows = []
    for tname, fn in tier_defs:
        accs_t, cnts_t = [], []
        for oof, sd in zip(oofs, stds):
            z_l, ok_l = [], []
            for _, g in df.groupby("series_key"):
                if len(g) < 3:
                    continue
                idx = g.index.to_numpy()
                yv = g["y_cen"].to_numpy(float)
                pv, sv = oof[idx], sd[idx]
                for i in range(len(idx)):
                    for j in range(i + 1, len(idx)):
                        if yv[i] == yv[j]:
                            continue
                        zij = abs(pv[i] - pv[j]) / (np.sqrt(sv[i] ** 2 + sv[j] ** 2) + 1e-12)
                        ok = 1.0 if (yv[i] - yv[j]) * (pv[i] - pv[j]) > 0 else (0.5 if pv[i] == pv[j] else 0.0)
                        z_l.append(zij)
                        ok_l.append(ok)
            z_arr, ok_arr = np.array(z_l), np.array(ok_l)
            m = fn(z_arr)
            if m.sum() > 0:
                accs_t.append(float(ok_arr[m].mean()))
                cnts_t.append(int(m.sum()))
        tier_rows.append({
            "tier": tname,
            "pairwise_acc_5x5_pct": round(100.0 * float(np.mean(accs_t)), 2) if accs_t else None,
            "mean_pairs": round(float(np.mean(cnts_t)), 1) if cnts_t else 0.0,
        })

    y_z_all, _ = _make_series_z_target(df, 0.25)
    abs_err_r1 = np.abs(y_z_all - oofs[0])
    ad_rho, ad_p = spearmanr(ad_dists[0], abs_err_r1)

    return {
        "metrics_5x5": {**avg_all, **std_all, **avg_mod},
        "metrics_rep1_all": rep_all[0],
        "metrics_rep1_mod": rep_mod[0],
        "boot_perm_rep1_all": boot_perm_all,
        "boot_perm_rep1_mod": boot_perm_mod,
        "z_gating_cumulative": gating_rows,
        "z_gating_tiers": tier_rows,
        "ad_5nn_spearman_rho": float(ad_rho),
        "ad_5nn_p_value": float(ad_p),
        "rep1_per_series": rep1_per_series,
    }


def run_nested_task2b_suite(d97: pd.DataFrame) -> dict[str, Any]:
    """Strict 5x5 outer LPO with inner 4-fold paper-grouped CV on compact physics + log1p(r_control)."""
    df = d97.copy()
    y_dy = df["delta_log1p"].to_numpy(float)
    r_ctrl = df["control_rate"].to_numpy(float)
    log_ctrl = df["control_log1p"].to_numpy(float)
    y_phys = df["co_rate_umol_gcat_h"].to_numpy(float)
    y_log = np.log1p(y_phys)
    nz = df["control_is_zero"].to_numpy(int) == 0

    r_p97, p_p97 = pearsonr(log_ctrl, y_dy)
    r_s97, p_s97 = spearmanr(log_ctrl, y_dy)
    r_p94, p_p94 = pearsonr(log_ctrl[nz], y_dy[nz])
    r_s94, p_s94 = spearmanr(log_ctrl[nz], y_dy[nz])

    df["log1p_ctrl"] = log_ctrl
    df["is_bonded_hj"] = ((df["has_heterojunction_design"].fillna(0) == 1) & (df["is_physical_mixture"].fillna(0) == 0)).astype(float)
    mf = df["modifier_family"].fillna("").astype(str).str.lower()
    df["is_sulfide"] = mf.str.contains(
        "cds|mos2|ws2|cu2s|cuxs|cus|nis|cos|ins|sulfide|zns|sns2|znse|ag2s|bi2s3|cdin2s4", regex=True
    ).astype(float)
    df["log1p_bet"] = np.log1p(pd.to_numeric(df["bet_m2_g"], errors="coerce").clip(lower=0))
    df["log1p_load"] = np.log1p(pd.to_numeric(df["candidate_loading_fraction"], errors="coerce").clip(lower=0) * 100.0)
    for col in ("bandgap_ev", "bet_m2_g", "candidate_loading_fraction"):
        v = pd.to_numeric(df[col], errors="coerce")
        s_min = v.groupby(df["group"]).transform("min")
        s_max = v.groupby(df["group"]).transform("max")
        rng = s_max - s_min
        frac = np.where(v.isna() | s_min.isna(), np.nan, np.where(rng > 1e-12, (v - s_min) / rng, 0.5))
        df[f"qfrac_{col}"] = frac
        df[f"qmid_{col}"] = np.where(np.isnan(frac), np.nan, np.abs(frac - 0.5))

    COMPACT_NUM = [
        "log1p_ctrl",
        "bandgap_ev",
        "delta_bandgap_ev",
        "log1p_bet",
        "delta_bet_m2_g",
        "log1p_load",
        "zis_electronegativity_mismatch",
        "zis_covalent_radius_mismatch",
        "modifier_component_count",
        "is_bonded_hj",
        "is_sulfide",
        "has_sulfur_vacancy_design",
        "has_dopant_design",
        "is_physical_mixture",
        "qfrac_bandgap_ev",
        "qmid_candidate_loading_fraction",
    ]

    grids = {
        "Huber_Compact_Ctrl": [
            HuberRegressor(alpha=3.0, max_iter=500),
            HuberRegressor(alpha=5.0, max_iter=500),
            HuberRegressor(alpha=10.0, max_iter=500),
        ],
        "SVR_Compact_Ctrl": [
            SVR(C=0.5, epsilon=0.1),
            SVR(C=1.0, epsilon=0.1),
            SVR(C=2.0, epsilon=0.1),
        ],
        "ElasticNet_Compact_Ctrl": [
            ElasticNet(alpha=0.10, l1_ratio=0.5, max_iter=2000),
            ElasticNet(alpha=0.15, l1_ratio=0.5, max_iter=2000),
            ElasticNet(alpha=0.25, l1_ratio=0.5, max_iter=2000),
        ],
        "XGB_L1_Compact_Ctrl": [
            XGBRegressor(n_estimators=120, max_depth=2, learning_rate=0.04, reg_lambda=15.0, objective="reg:absoluteerror", subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=1, verbosity=0),
            XGBRegressor(n_estimators=160, max_depth=2, learning_rate=0.03, reg_lambda=20.0, objective="reg:absoluteerror", subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=1, verbosity=0),
        ],
        "RF_L1_Compact_Ctrl": [
            RandomForestRegressor(n_estimators=120, criterion="absolute_error", min_samples_leaf=3, max_features=0.6, random_state=42, n_jobs=1),
            RandomForestRegressor(n_estimators=120, criterion="absolute_error", min_samples_leaf=4, max_features=0.6, random_state=42, n_jobs=1),
        ],
    }

    def _score_list(oofs_dy: list[np.ndarray]) -> dict[str, float]:
        buf: dict[str, list[float]] = {k: [] for k in (
            "dy_r2_all", "dy_r2_94", "log_r2_all", "log_r2_94",
            "phys_r2_all", "phys_r2_94", "phys_rmse_all", "phys_rmse_94",
            "phys_mae_all", "phys_mae_94", "log_mae_all", "log_mae_94", "lpo_pair_acc", "lpo_macro_rho",
        )}
        for oof in oofs_dy:
            p_log = np.maximum(0.0, log_ctrl + oof)
            p_phys = np.maximum(0.0, np.expm1(p_log))
            buf["dy_r2_all"].append(float(r2_score(y_dy, oof)))
            buf["dy_r2_94"].append(float(r2_score(y_dy[nz], oof[nz])))
            buf["log_r2_all"].append(float(r2_score(y_log, p_log)))
            buf["log_r2_94"].append(float(r2_score(y_log[nz], p_log[nz])))
            buf["phys_r2_all"].append(float(r2_score(y_phys, p_phys)))
            buf["phys_r2_94"].append(float(r2_score(y_phys[nz], p_phys[nz])))
            buf["phys_rmse_all"].append(float(np.sqrt(mean_squared_error(y_phys, p_phys))))
            buf["phys_rmse_94"].append(float(np.sqrt(mean_squared_error(y_phys[nz], p_phys[nz]))))
            buf["phys_mae_all"].append(float(mean_absolute_error(y_phys, p_phys)))
            buf["phys_mae_94"].append(float(mean_absolute_error(y_phys[nz], p_phys[nz])))
            buf["log_mae_all"].append(float(mean_absolute_error(y_log, p_log)))
            buf["log_mae_94"].append(float(mean_absolute_error(y_log[nz], p_log[nz])))
            tmp = pd.DataFrame({"group": df["group"], "y": y_dy, "p": oof, "phys": y_phys})
            ms, _ = eval_group_ranking(tmp, "group", "y", "p", min_n=3, phys_col="phys")
            buf["lpo_pair_acc"].append(float(ms["macro_pairwise_acc"]))
            buf["lpo_macro_rho"].append(float(ms["macro_spearman_rho"]))
        return {k: float(np.mean(v)) for k, v in buf.items()}

    oofs_ctrl0 = [np.zeros(len(df)) for _ in SEEDS_5]
    oofs_med = []
    for seed in SEEDS_5:
        oof = np.zeros(len(df))
        for tr, te in make_shuffled_group_folds(df["group"], 5, seed):
            oof[te] = float(np.median(y_dy[tr]))
        oofs_med.append(oof)

    all_model_oofs: dict[str, list[np.ndarray]] = {
        "Baseline_MeasuredControl": oofs_ctrl0,
        "Baseline_TrainMedianDelta": oofs_med,
    }

    for mname, cand_list in grids.items():
        oofs_m = []
        for seed in SEEDS_5:
            oof = np.zeros(len(df), dtype=float)
            for fold_i, (tr, te) in enumerate(make_shuffled_group_folds(df["group"], 5, seed)):
                tr_df, te_df = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
                assert set(tr_df["group"]).isdisjoint(set(te_df["group"]))

                best_est = cand_list[0]
                if len(cand_list) > 1:
                    best_mae = 1e9
                    in_folds = make_shuffled_group_folds(tr_df["group"], 4, seed + 200 + fold_i)
                    y_tr_in = tr_df["delta_log1p"].to_numpy(float)
                    in_cache2 = []
                    for itr, ival in in_folds:
                        pre_i = Pipeline([
                            ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("sc", RobustScaler(quantile_range=(10.0, 90.0))),
                        ])
                        Xi_tr = pre_i.fit_transform(tr_df.iloc[itr][COMPACT_NUM])
                        Xi_val = pre_i.transform(tr_df.iloc[ival][COMPACT_NUM])
                        in_cache2.append((itr, ival, Xi_tr, Xi_val))
                    for cand in cand_list:
                        in_oof = np.zeros(len(tr_df))
                        for itr, ival, Xi_tr, Xi_val in in_cache2:
                            m_i = clone(cand).fit(Xi_tr, y_tr_in[itr])
                            in_oof[ival] = m_i.predict(Xi_val)
                        mae_i = float(mean_absolute_error(y_tr_in, in_oof))
                        if mae_i < best_mae:
                            best_mae = mae_i
                            best_est = cand

                pre = Pipeline([
                    ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("sc", RobustScaler(quantile_range=(10.0, 90.0))),
                ])
                X_tr = pre.fit_transform(tr_df[COMPACT_NUM])
                X_te = pre.transform(te_df[COMPACT_NUM])
                m = clone(best_est).fit(X_tr, y_dy[tr])
                lo, hi = float(np.min(y_dy[tr]) - 0.25), float(np.max(y_dy[tr]) + 0.25)
                oof[te] = np.clip(m.predict(X_te), lo, hi)
            oofs_m.append(oof)
        all_model_oofs[mname] = oofs_m

    all_model_oofs["Blend_Huber_XGB_L1_50_50"] = [
        0.5 * a + 0.5 * b for a, b in zip(all_model_oofs["Huber_Compact_Ctrl"], all_model_oofs["XGB_L1_Compact_Ctrl"])
    ]

    summary_rows = []
    for mname, oofs_m in all_model_oofs.items():
        sc = _score_list(oofs_m)
        sc["model"] = mname
        summary_rows.append(sc)
    sum_df = pd.DataFrame(summary_rows)
    cols_ord = ["model", "dy_r2_all", "dy_r2_94", "log_r2_all", "log_r2_94", "phys_r2_all", "phys_r2_94", "phys_rmse_all", "phys_rmse_94", "phys_mae_all", "phys_mae_94", "log_mae_all", "log_mae_94", "lpo_pair_acc", "lpo_macro_rho"]
    sum_df = sum_df[cols_ord]

    oof_df = df[["group", "candidate_label", "control_rate", "control_is_zero", "co_rate_umol_gcat_h", "delta_log1p"]].copy()
    for mname, oofs_m in all_model_oofs.items():
        oof_df[f"pred_dy_{mname}"] = np.mean(oofs_m, axis=0)

    return {
        "diminishing_returns_corr": {
            "all_97": {"pearson_r": float(r_p97), "pearson_p": float(p_p97), "spearman_rho": float(r_s97), "spearman_p": float(p_s97)},
            "nonzero_94": {"pearson_r": float(r_p94), "pearson_p": float(p_p94), "spearman_rho": float(r_s94), "spearman_p": float(p_s94)},
        },
        "summary_df": sum_df,
        "oof_df": oof_df,
    }


def run_all_physics_enhanced() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ORIGIN_MAIN.mkdir(parents=True, exist_ok=True)

    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    d97 = pd.read_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv")
    df1 = prepare_task1b_features(d209)

    PHYS5_NUM = ["is_sulfide_partner", "is_bonded_hj", "is_dual_hj_sv", "log1p_bet", "log1p_loading"]
    PHYS_CAT = ["partner_class"]
    QDIFF_4 = [f"qdiff_{c}" for c in ("bandgap_ev", "bet_m2_g", "loading_fraction_clean", "zis_electronegativity_mismatch")]

    MAT_NUM = T1_PHYS_NUM + T1_COMP_NUM
    MAT_CAT = T1_MAT_CAT
    BASE_NUM = MAT_NUM + T1_PROTO_NUM
    BASE_CAT = MAT_CAT + T1_PROTO_CAT

    configs = [
        ("Protocol_only_neg_control", T1_PROTO_NUM, T1_PROTO_CAT, True),
        ("PhysET_Mat_Only_yserz", MAT_NUM + PHYS5_NUM, MAT_CAT + PHYS_CAT, False),
        ("PhysET_Mat_Prot_yserz", BASE_NUM + PHYS5_NUM, BASE_CAT + PHYS_CAT, False),
        ("PhysET_Mat_Prot_QDiff4_yserz", BASE_NUM + PHYS5_NUM + QDIFF_4, BASE_CAT + PHYS_CAT, False),
    ]

    t1_results = {}
    t1_rows = []
    print("=== TASK 1B STRICT NESTED 5x5 LPO PHYSICS-ENHANCED BENCHMARK ===")
    for cname, nc, cc, is_proto in configs:
        res = run_nested_task1b_model(df1, nc, cc, is_protocol_only=is_proto)
        m5 = res["metrics_5x5"]
        b_all = res["boot_perm_rep1_all"]
        b_mod = res["boot_perm_rep1_mod"]
        t1_results[cname] = {k: v for k, v in res.items() if k != "rep1_per_series"}
        row = {
            "model": cname,
            **m5,
            "rep1_pair_acc": res["metrics_rep1_all"]["macro_pairwise_acc"],
            "rep1_med_rho": res["metrics_rep1_all"]["median_spearman_rho"],
            "rep1_macro_rho": res["metrics_rep1_all"]["macro_spearman_rho"],
            "rep1_ndcg3": res["metrics_rep1_all"]["macro_ndcg_at_3"],
            "rep1_top3": res["metrics_rep1_all"]["best_in_top3_rate"],
            "rep1_perm_p_pair": b_all["permutation_null"]["pairwise_acc"]["p_value"],
            "rep1_perm_p_rho": b_all["permutation_null"]["spearman_rho"]["p_value"],
            "rep1_mod_pair_acc": res["metrics_rep1_mod"]["macro_pairwise_acc"],
            "rep1_mod_perm_p_pair": b_mod["permutation_null"]["pairwise_acc"]["p_value"],
            "rep1_mod_perm_p_rho": b_mod["permutation_null"]["spearman_rho"]["p_value"],
            "z15_pair_acc_5x5": res["z_gating_cumulative"][1]["pairwise_acc_5x5_pct"],
            "z30_pair_acc_5x5": res["z_gating_cumulative"][2]["pairwise_acc_5x5_pct"],
            "z100_pair_acc_5x5": res["z_gating_cumulative"][5]["pairwise_acc_5x5_pct"],
            "ad_5nn_rho": res["ad_5nn_spearman_rho"],
            "ad_5nn_p": res["ad_5nn_p_value"],
        }
        t1_rows.append(row)
        print(
            f"  {cname:30s} | Pair={100*m5['macro_pairwise_acc']:5.1f}% (r1:{100*row['rep1_pair_acc']:5.1f}%, p={row['rep1_perm_p_pair']:.4f}) | "
            f"MedR={m5['median_spearman_rho']:.3f} | MacR={m5['macro_spearman_rho']:.3f} | "
            f"NDCG3={100*m5['macro_ndcg_at_3']:5.1f}% | Top3={100*m5['best_in_top3_rate']:5.1f}% | "
            f"ModP={100*m5['mod_macro_pairwise_acc']:5.1f}% (p={row['rep1_mod_perm_p_pair']:.4f}) | "
            f"z>=0.15:{row['z15_pair_acc_5x5']:5.1f}% | z>=1.0:{row['z100_pair_acc_5x5']:5.1f}%"
        )
        if cname == "PhysET_Mat_Prot_QDiff4_yserz":
            res["rep1_per_series"].to_csv(OUT_DIR / "task1b_physics_qdiff4_per_series.csv", index=False)
            pd.DataFrame(res["z_gating_cumulative"]).to_csv(OUT_DIR / "task1b_physics_qdiff4_z_gating.csv", index=False)
            pd.DataFrame(res["z_gating_tiers"]).to_csv(ORIGIN_MAIN / "Fig08f_PhysicsEnhanced_Gating.csv", index=False)
        if cname == "PhysET_Mat_Prot_yserz":
            res["rep1_per_series"].to_csv(OUT_DIR / "task1b_physics_per_series.csv", index=False)
            pd.DataFrame(res["z_gating_cumulative"]).to_csv(OUT_DIR / "task1b_physics_z_gating.csv", index=False)
        if cname == "PhysET_Mat_Only_yserz":
            res["rep1_per_series"].to_csv(OUT_DIR / "task1b_physics_matonly_per_series.csv", index=False)
            pd.DataFrame(res["z_gating_cumulative"]).to_csv(OUT_DIR / "task1b_physics_matonly_z_gating.csv", index=False)

    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(OUT_DIR / "task1b_physics_lpo_summary.csv", index=False)
    t1_df.to_csv(ORIGIN_MAIN / "Fig04_PhysicsEnhanced_Upgrade.csv", index=False)

    print("\n=== TASK 2B STRICT NESTED 5x5 LPO DIMINISHING-RETURNS COMPACT PHYSICS BENCHMARK ===")
    t2_res = run_nested_task2b_suite(d97)
    t2_df = t2_res["summary_df"]
    t2_df.to_csv(OUT_DIR / "task2b_physics_lpo_summary.csv", index=False)
    t2_res["oof_df"].to_csv(OUT_DIR / "task2b_physics_oof_predictions.csv", index=False)
    for _, r in t2_df.iterrows():
        print(
            f"  {r['model']:28s} | dyR2={r['dy_r2_all']:+.3f}({r['dy_r2_94']:+.3f}) | "
            f"logR2={r['log_r2_all']:+.3f}({r['log_r2_94']:+.3f}) | physR2={r['phys_r2_all']:+.3f}({r['phys_r2_94']:+.3f}) | "
            f"RMSE={r['phys_rmse_all']:5.1f}({r['phys_rmse_94']:5.1f}) | MAE={r['phys_mae_all']:5.1f}({r['phys_mae_94']:5.1f}) | "
            f"Pair={100*r['lpo_pair_acc']:5.1f}%"
        )

    summary = {
        "task1b_physics_enhanced": t1_results,
        "task2b_diminishing_returns_corr": t2_res["diminishing_returns_corr"],
        "task2b_physics_enhanced": t2_df.to_dict(orient="records"),
    }
    (OUT_DIR / "physics_enhanced_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all physics-enhanced nested LPO outputs to {OUT_DIR}")
    return summary


if __name__ == "__main__":
    run_all_physics_enhanced()
