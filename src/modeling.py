"""Nested cross-validation engine across eight regression families and feature ablations.

Evaluates four validation tasks:
  - Task 1a: Cross-paper absolute ln(1 + r/r*) prediction (209 records, 57 DOI groups).
  - Task 1b: Within-study-centered unseen-paper ranking across 27 identical-protocol series.
  - Task 2a: Within-paper control-relative nested CV (97 matched formulations, 18 papers).
  - Task 2b: Leave-paper-out control-relative nested CV (97 formulations and 94 nonzero-control subset).
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from data_curation import (
    BANNED_COLUMNS,
    CURATED_DIR,
    RELEASE_ROOT,
    T1_COMP_NUM,
    T1_MAT_CAT,
    T1_PHYS_NUM,
    T1_PROTO_CAT,
    T1_PROTO_NUM,
    T2_BROAD_CAT,
    T2_CHAR_NUM,
    T2_COMP_NUM,
    T2_HIGHCARD_CAT,
    T2_PROTO_CAT,
    T2_PROTO_NUM,
    T2_SERIES_CAT,
    T2_SERIES_RAW_NUM,
)

RESULTS_DIR = RELEASE_ROOT / "results" / "modeling"
MODELS_DIR = RELEASE_ROOT / "results" / "saved_models"


class CollinearPruner(BaseEstimator, TransformerMixin):
    """Fold-local collinearity pruner removing features with |Pearson r| > threshold (Zhang et al. 2024)."""

    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        if arr.shape[1] <= 1:
            self.keep_idx_ = list(range(arr.shape[1]))
            return self
        corr = np.abs(np.corrcoef(arr, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        keep: list[int] = []
        for i in range(arr.shape[1]):
            if not any(corr[i, j] > self.threshold for j in keep):
                keep.append(i)
        self.keep_idx_ = keep
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return arr[:, self.keep_idx_]

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"x{i}" for i in self.keep_idx_], dtype=object)
        return np.asarray(input_features, dtype=object)[self.keep_idx_]


def make_shuffled_group_folds(groups: pd.Series, n_splits: int = 5, seed: int = 17001) -> list[tuple[np.ndarray, np.ndarray]]:
    g = pd.Series(groups).reset_index(drop=True).astype(str)
    sizes = g.value_counts().to_dict()
    rng = np.random.default_rng(seed)
    ug = sorted(g.unique())
    rng.shuffle(ug)
    loads = np.zeros(n_splits, dtype=int)
    g2f: dict[str, int] = {}
    for grp in sorted(ug, key=lambda x: (-sizes[x], rng.random())):
        f = int(np.argmin(loads))
        g2f[grp] = f
        loads[f] += sizes[grp]
    assign = g.map(g2f).to_numpy()
    return [(np.flatnonzero(assign != f), np.flatnonzero(assign == f)) for f in range(n_splits)]


def make_within_paper_folds(groups: pd.Series, n_splits: int = 5, seed: int = 20260926) -> list[tuple[np.ndarray, np.ndarray]]:
    g = pd.Series(groups).reset_index(drop=True).astype(str)
    rng = np.random.default_rng(seed)
    assign = np.full(len(g), -1, dtype=int)
    loads = np.zeros(n_splits, dtype=int)
    for _, pos in g.groupby(g).groups.items():
        pos_arr = np.asarray(list(pos), dtype=int)
        rng.shuffle(pos_arr)
        start = int(np.argmin(loads))
        for k, idx in enumerate(pos_arr):
            f = (start + k) % n_splits
            assign[idx] = f
            loads[f] += 1
    folds = []
    for f in range(n_splits):
        tr = np.flatnonzero(assign != f)
        te = np.flatnonzero(assign == f)
        assert set(g.iloc[te]) <= set(g.iloc[tr]), "Missing same-paper sibling in within-paper CV"
        folds.append((tr, te))
    return folds


def add_foldsafe_series_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute series min/max scaling strictly from train_df (zero transductive leakage)."""
    tr = train_df.copy()
    te = test_df.copy()
    grp_cols = ["group", "candidate_series_basis"]
    stats = tr.groupby(grp_cols, dropna=False)["candidate_series_value"].agg(["min", "max"]).reset_index()
    for out in (tr, te):
        m = out[grp_cols].merge(stats, on=grp_cols, how="left")
        mn = m["min"].to_numpy(float)
        mx = m["max"].to_numpy(float)
        rng = mx - mn
        val = pd.to_numeric(out["candidate_series_value"], errors="coerce").to_numpy(float)
        scaled = np.where(np.isnan(val) | np.isnan(mn), np.nan, np.where(rng > 0, (val - mn) / rng, 0.5))
        out["fs_series_scaled"] = scaled
        out["fs_series_scaled_sq"] = scaled ** 2
        out["fs_series_dist_mid"] = np.abs(scaled - 0.5)
    return tr, te


def build_preprocessor(num_cols: list[str], cat_cols: list[str], min_freq: int = 2, prune_r: float | None = None) -> Pipeline:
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
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq, sparse_output=False)),
            ]),
            cat_cols,
        ))
    steps: list[tuple[str, Any]] = [
        ("ct", ColumnTransformer(trans, remainder="drop", verbose_feature_names_out=True)),
        ("var", VarianceThreshold(threshold=0.0)),
    ]
    if prune_r is not None:
        steps.append(("collinear", CollinearPruner(threshold=prune_r)))
    return Pipeline(steps)


def get_model_grid(seed: int = 42, fast_inner: bool = False) -> dict[str, list[Any]]:
    ntree = 120 if fast_inner else 250
    nxgb = 120 if fast_inner else 200
    nhgb = 100 if fast_inner else 150
    return {
        "ExtraTrees": [
            ExtraTreesRegressor(n_estimators=ntree, min_samples_leaf=2, max_features=0.7, random_state=seed, n_jobs=1),
            ExtraTreesRegressor(n_estimators=ntree, min_samples_leaf=4, max_features=0.7, random_state=seed, n_jobs=1),
            ExtraTreesRegressor(n_estimators=ntree, min_samples_leaf=2, max_features=0.5, random_state=seed, n_jobs=1),
        ],
        "RandomForest": [
            RandomForestRegressor(n_estimators=ntree, min_samples_leaf=2, max_features=0.7, random_state=seed, n_jobs=1),
            RandomForestRegressor(n_estimators=ntree, min_samples_leaf=4, max_features=0.7, random_state=seed, n_jobs=1),
        ],
        "XGBoost": [
            XGBRegressor(n_estimators=nxgb, max_depth=2, learning_rate=0.04, subsample=0.8, colsample_bytree=0.75, min_child_weight=4.0, reg_lambda=10.0, random_state=seed, n_jobs=1, verbosity=0),
            XGBRegressor(n_estimators=nxgb, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.75, min_child_weight=5.0, reg_lambda=15.0, random_state=seed, n_jobs=1, verbosity=0),
        ],
        "HistGradientBoosting": [
            HistGradientBoostingRegressor(max_iter=nhgb, learning_rate=0.05, max_leaf_nodes=9, min_samples_leaf=8, l2_regularization=10.0, random_state=seed),
            HistGradientBoostingRegressor(max_iter=nhgb, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=5, l2_regularization=20.0, random_state=seed),
        ],
        "SVR": [
            SVR(C=0.5, epsilon=0.1, gamma="scale"),
            SVR(C=2.0, epsilon=0.1, gamma="scale"),
            SVR(C=10.0, epsilon=0.1, gamma="scale"),
        ],
        "Ridge": [
            Ridge(alpha=1.0),
            Ridge(alpha=10.0),
            Ridge(alpha=100.0),
        ],
        "MLP": [
            MLPRegressor(hidden_layer_sizes=(24, 12), alpha=0.05, learning_rate_init=0.004, max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed),
            MLPRegressor(hidden_layer_sizes=(32, 16), alpha=0.2, learning_rate_init=0.004, max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed),
        ],
        "KNN": [
            KNeighborsRegressor(n_neighbors=3, weights="distance", p=2),
            KNeighborsRegressor(n_neighbors=5, weights="distance", p=2),
            KNeighborsRegressor(n_neighbors=7, weights="distance", p=2),
        ],
    }


def _tie_safe_order_metrics(yv: np.ndarray, pv: np.ndarray, ph: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """Compute tie-safe (order-invariant) top1, top3, NDCG@3, and log10 regret."""
    best_y = float(np.max(yv))
    rel = (yv - yv.min()) / (yv.max() - yv.min())
    k = min(3, len(yv))
    ideal = np.argsort(-yv)
    idcg = sum((2.0 ** rel[ideal[i]] - 1.0) / np.log2(i + 2) for i in range(k))
    has_ties = len(np.unique(np.round(pv, 10))) < len(pv)
    n_draws = 100 if has_ties else 1
    rng = np.random.default_rng(12345)
    t1s, t3s, ndcgs, regs = [], [], [], []
    for _ in range(n_draws):
        if has_ties:
            noise = rng.uniform(0, 1e-12, size=len(pv))
            order = np.argsort(-(np.round(pv, 10) + noise))
        else:
            order = np.argsort(-pv)
        t1s.append(float(yv[order[0]] == best_y))
        t3s.append(float(best_y in yv[order[:k]]))
        dcg = sum((2.0 ** rel[order[i]] - 1.0) / np.log2(i + 2) for i in range(k))
        ndcgs.append(float(dcg / idcg) if idcg > 0 else 1.0)
        if ph is not None:
            regs.append(float(np.log10(1.0 + np.max(ph)) - np.log10(1.0 + ph[order[0]])))
        else:
            regs.append(float((best_y - yv[order[0]]) / np.log(10.0)))
    return float(np.mean(t1s)), float(np.mean(t3s)), float(np.mean(ndcgs)), float(np.mean(regs))


def eval_group_ranking(
    df: pd.DataFrame,
    group_col: str,
    y_col: str,
    p_col: str,
    min_n: int = 3,
    phys_col: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute tie-safe macro/median Spearman, Kendall, pairwise accuracy, NDCG@3, top-1/top-3, and log10 regret."""
    per_rows = []
    for grp_id, grp in df.groupby(group_col):
        yv = grp[y_col].to_numpy(float)
        pv = grp[p_col].to_numpy(float)
        if len(grp) < min_n or len(np.unique(yv)) < 2:
            continue
        if len(np.unique(np.round(pv, 10))) > 1:
            rho = float(spearmanr(yv, pv).statistic)
            tau = float(kendalltau(yv, pv).statistic)
        else:
            rho, tau = 0.0, 0.0
        ph = grp[phys_col].to_numpy(float) if phys_col is not None else None
        top1, top3, ndcg3, regret_log10 = _tie_safe_order_metrics(yv, pv, ph)
        ok, tot = 0.0, 0
        for i in range(len(yv)):
            for j in range(i + 1, len(yv)):
                if yv[i] != yv[j]:
                    tot += 1
                    diff_p = np.round(pv[i], 10) - np.round(pv[j], 10)
                    if (yv[i] - yv[j]) * diff_p > 0:
                        ok += 1.0
                    elif diff_p == 0:
                        ok += 0.5
        pair_acc = float(ok / tot) if tot > 0 else np.nan
        per_rows.append({
            "group": grp_id,
            "n": int(len(grp)),
            "spearman_rho": rho,
            "kendall_tau": tau,
            "pairwise_acc": pair_acc,
            "ndcg_at_3": ndcg3,
            "top1_hit": top1,
            "best_in_top3": top3,
            "top1_regret_log10": regret_log10,
        })
    per_df = pd.DataFrame(per_rows)
    if per_df.empty:
        return {"k_groups": 0}, per_df
    summary = {
        "k_groups": int(len(per_df)),
        "macro_spearman_rho": float(per_df["spearman_rho"].mean()),
        "median_spearman_rho": float(per_df["spearman_rho"].median()),
        "macro_kendall_tau": float(per_df["kendall_tau"].mean()),
        "macro_pairwise_acc": float(per_df["pairwise_acc"].mean()),
        "macro_ndcg_at_3": float(per_df["ndcg_at_3"].mean()),
        "top1_hit_rate": float(per_df["top1_hit"].mean()),
        "top1_hits": int(per_df["top1_hit"].sum()),
        "best_in_top3_rate": float(per_df["best_in_top3"].mean()),
        "best_in_top3_hits": int(per_df["best_in_top3"].sum()),
        "mean_top1_regret_log10": float(per_df["top1_regret_log10"].mean()),
    }
    return summary, per_df


def bootstrap_and_permutation_ranking(
    per_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    group_col: str,
    y_col: str,
    n_boot: int = 1500,
    n_perm: int = 1000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Compute whole-group bootstrap 95% CIs and exact within-group permutation p-values."""
    rng = np.random.default_rng(seed)
    n_g = len(per_df)
    metrics = ["spearman_rho", "kendall_tau", "pairwise_acc", "ndcg_at_3", "top1_hit", "best_in_top3"]
    obs = {m: float(per_df[m].mean()) for m in metrics}
    obs["median_spearman_rho"] = float(per_df["spearman_rho"].median())

    boot_out: dict[str, Any] = {}
    for m in metrics:
        vals = per_df[m].to_numpy(float)
        idx = rng.integers(0, n_g, size=(n_boot, n_g))
        means = vals[idx].mean(axis=1)
        boot_out[m] = {
            "mean": round(obs[m], 4),
            "ci95_low": round(float(np.percentile(means, 2.5)), 4),
            "ci95_high": round(float(np.percentile(means, 97.5)), 4),
        }
    vals_rho = per_df["spearman_rho"].to_numpy(float)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    meds = np.median(vals_rho[idx], axis=1)
    boot_out["median_spearman_rho"] = {
        "median": round(obs["median_spearman_rho"], 4),
        "ci95_low": round(float(np.percentile(meds, 2.5)), 4),
        "ci95_high": round(float(np.percentile(meds, 97.5)), 4),
    }

    elig_groups = set(per_df["group"])
    sub = raw_df[raw_df[group_col].isin(elig_groups)][[group_col, y_col]].copy()
    perm_stats = {m: np.zeros(n_perm) for m in ["spearman_rho", "pairwise_acc", "ndcg_at_3", "top1_hit", "best_in_top3"]}
    grouped_y = [g[y_col].to_numpy(float) for _, g in sub.groupby(group_col)]
    for b in range(n_perm):
        rhos, pas, ndcgs, t1s, t3s = [], [], [], [], []
        for yv in grouped_y:
            pv = rng.random(len(yv))
            order = np.argsort(-pv)
            rhos.append(float(spearmanr(yv, pv).statistic))
            best_y = yv.max()
            t1s.append(int(yv[order[0]] == best_y))
            t3s.append(int(best_y in yv[order[:min(3, len(yv))]]))
            rel = (yv - yv.min()) / (yv.max() - yv.min())
            k = min(3, len(yv))
            dcg = sum((2.0 ** rel[order[i]] - 1.0) / np.log2(i + 2) for i in range(k))
            ideal = np.argsort(-yv)
            idcg = sum((2.0 ** rel[ideal[i]] - 1.0) / np.log2(i + 2) for i in range(k))
            ndcgs.append(dcg / idcg if idcg > 0 else 1.0)
            ok, tot = 0.0, 0
            for i in range(len(yv)):
                for j in range(i + 1, len(yv)):
                    if yv[i] != yv[j]:
                        tot += 1
                        ok += 1.0 if (yv[i] - yv[j]) * (pv[i] - pv[j]) > 0 else 0.0
            pas.append(ok / tot)
        perm_stats["spearman_rho"][b] = np.mean(rhos)
        perm_stats["pairwise_acc"][b] = np.mean(pas)
        perm_stats["ndcg_at_3"][b] = np.mean(ndcgs)
        perm_stats["top1_hit"][b] = np.mean(t1s)
        perm_stats["best_in_top3"][b] = np.mean(t3s)

    perm_out = {}
    for m, arr in perm_stats.items():
        p_val = float((1 + np.sum(arr >= obs[m])) / (n_perm + 1))
        perm_out[m] = {
            "null_mean": round(float(arr.mean()), 4),
            "p_value": round(p_val, 5),
        }
    return {"bootstrap_95ci": boot_out, "permutation_null": perm_out}


def run_task1_209(d209: pd.DataFrame) -> dict[str, Any]:
    """Task 1a (absolute log1p LPO) + Task 1b (within-study-centered unseen-paper ranking)."""
    print("\nTASK 1: 209-ROW / 57-DOI STRICT NESTED LPO", flush=True)
    assert not (set(d209.columns) & BANNED_COLUMNS), "Banned column detected in Task 1 data!"

    y_ph = d209["co_rate_umol_gcat_h"].to_numpy(float)
    y_log = d209["log1p_co_rate"].to_numpy(float)
    seeds = [17001, 17002, 17003, 17004, 17005]

    profiles = {
        "Protocol_only": (T1_PROTO_NUM, T1_PROTO_CAT, None),
        "Materials_only": (T1_PHYS_NUM + T1_COMP_NUM, T1_MAT_CAT, None),
        "Materials_plus_Protocol": (T1_PHYS_NUM + T1_COMP_NUM + T1_PROTO_NUM, T1_MAT_CAT + T1_PROTO_CAT, None),
        "Materials_plus_Protocol_pruned_r08": (T1_PHYS_NUM + T1_COMP_NUM + T1_PROTO_NUM, T1_MAT_CAT + T1_PROTO_CAT, 0.8),
    }

    base_lr2, base_pr2, base_prmse = [], [], []
    for seed in seeds:
        folds = make_shuffled_group_folds(d209["paper_group"], 5, seed)
        p = np.zeros(len(d209))
        for tr_i, te_i in folds:
            p[te_i] = float(np.mean(y_log[tr_i]))
        base_lr2.append(r2_score(y_log, p))
        ph = np.maximum(np.expm1(p), 0.0)
        base_pr2.append(r2_score(y_ph, ph))
        base_prmse.append(np.sqrt(mean_squared_error(y_ph, ph)))
    print(f"Task 1a Baseline [train mean log1p]: logR2={np.mean(base_lr2):+.3f}, physR2={np.mean(base_pr2):+.3f}, physRMSE={np.mean(base_prmse):.1f}", flush=True)

    t1a_rows = [{
        "profile": "Baseline", "family": "TrainMeanLog",
        "log_r2_mean": float(np.mean(base_lr2)), "log_r2_sd": float(np.std(base_lr2)),
        "log_rmse_mean": float(np.sqrt(mean_squared_error(y_log, p))),
        "phys_r2_mean": float(np.mean(base_pr2)), "phys_rmse_mean": float(np.mean(base_prmse)),
        "phys_mae_mean": float(mean_absolute_error(y_ph, np.maximum(np.expm1(p), 0.0))),
    }]
    t1b_rows = []
    t1a_oof_rep1_rows = []
    t1b_oof_rep1_rows = []

    models_grid_inner = get_model_grid(seed=17001, fast_inner=True)
    models_grid_outer = get_model_grid(seed=17001, fast_inner=False)
    save_t1b_dir = MODELS_DIR / "task1b_centered_lpo"
    save_t1b_dir.mkdir(parents=True, exist_ok=True)
    save_t1a_dir = MODELS_DIR / "task1a_abs_lpo"
    save_t1a_dir.mkdir(parents=True, exist_ok=True)

    ablation_fams = ["ExtraTrees", "SVR", "RandomForest", "XGBoost", "Ridge"]

    for pname, (nc, cc, prune_r) in profiles.items():
        is_main = pname == "Materials_plus_Protocol"
        fam_list = list(models_grid_outer.keys()) if is_main else ablation_fams
        use_seeds = seeds if is_main else seeds[:3]
        print(f"\n--- Task 1 Profile: {pname} ({len(fam_list)} families, {len(use_seeds)}x5 nested LPO) ---", flush=True)
        for fam in fam_list:
            ests_in = models_grid_inner[fam]
            ests_out = models_grid_outer[fam]
            a_lr2, a_lrmse, a_pr2, a_prmse, a_pmae = [], [], [], [], []
            b_paper_stats, b_proto_stats, b_modonly_stats = [], [], []
            rep1_t1a_pred = None
            rep1_t1b_pred = None

            for rep_i, seed in enumerate(use_seeds):
                outer_folds = make_shuffled_group_folds(d209["paper_group"], 5, seed)
                oof_log = np.zeros(len(d209))
                oof_cen = np.zeros(len(d209))

                for fold_idx, (tr_i, te_i) in enumerate(outer_folds):
                    tr = d209.iloc[tr_i].reset_index(drop=True)
                    te = d209.iloc[te_i].reset_index(drop=True)
                    kn = [c for c in nc if tr[c].notna().mean() >= 0.20 and tr[c].nunique(dropna=True) > 1]
                    kc = [c for c in cc if tr[c].nunique(dropna=True) > 1]
                    inner_folds = make_shuffled_group_folds(tr["paper_group"], 3, seed + 100 + fold_idx)

                    best_idx_a, best_sc_a = 0, np.inf
                    for c_i, est in enumerate(ests_in):
                        in_p = np.zeros(len(tr))
                        for itr, ite in inner_folds:
                            itr_d, ite_d = tr.iloc[itr], tr.iloc[ite]
                            kn_in = [c for c in kn if itr_d[c].notna().any()]
                            pipe = Pipeline([("pre", build_preprocessor(kn_in, kc, prune_r=prune_r)), ("est", clone(est))])
                            pipe.fit(itr_d[kn_in + kc], itr_d["log1p_co_rate"].to_numpy(float))
                            in_p[ite] = pipe.predict(ite_d[kn_in + kc])
                        sc = float(np.sqrt(mean_squared_error(tr["log1p_co_rate"].to_numpy(float), in_p)))
                        if sc < best_sc_a:
                            best_sc_a, best_idx_a = sc, c_i
                    pipe_a = Pipeline([("pre", build_preprocessor(kn, kc, prune_r=prune_r)), ("est", clone(ests_out[best_idx_a]))])
                    pipe_a.fit(tr[kn + kc], tr["log1p_co_rate"].to_numpy(float))
                    hi_clip = float(tr["log1p_co_rate"].max()) + 0.25
                    raw_a = np.asarray(pipe_a.predict(te[kn + kc]), float)
                    oof_log[te_i] = np.clip(raw_a, 0.0, hi_clip)

                    if rep_i == 0 and pname == "Materials_plus_Protocol" and fam in ("Ridge", "RandomForest", "ExtraTrees", "XGBoost"):
                        joblib.dump({
                            "pipeline": pipe_a, "features": kn + kc, "num_cols": kn, "cat_cols": kc,
                            "hi_clip": hi_clip, "train_idx": tr_i, "test_idx": te_i,
                            "test_raw_pred": raw_a, "test_clipped_pred": oof_log[te_i],
                        }, save_t1a_dir / f"{fam}_fold{fold_idx+1}.joblib")

                    multi_mask = tr.groupby("paper_group")["log1p_co_rate"].transform("size") >= 2
                    tr_m = tr.loc[multi_mask].reset_index(drop=True)
                    y_cen_tr = (tr_m["log1p_co_rate"] - tr_m.groupby("paper_group")["log1p_co_rate"].transform("mean")).to_numpy(float)

                    kn_v = [c for c in kn if sum(g[c].nunique(dropna=True) > 1 for _, g in tr_m.groupby("paper_group")) >= 2]
                    kc_v = [c for c in kc if sum(g[c].nunique(dropna=True) > 1 for _, g in tr_m.groupby("paper_group")) >= 2]
                    if not kn_v and not kc_v:
                        oof_cen[te_i] = 0.0
                        continue

                    inner_folds_m = make_shuffled_group_folds(tr_m["paper_group"], 3, seed + 200 + fold_idx)
                    best_idx_b, best_sc_b = 0, np.inf
                    for c_i, est in enumerate(ests_in):
                        in_p = np.zeros(len(tr_m))
                        for itr, ite in inner_folds_m:
                            itr_d, ite_d = tr_m.iloc[itr], tr_m.iloc[ite]
                            kn_in = [c for c in kn_v if itr_d[c].notna().any()]
                            pipe = Pipeline([("pre", build_preprocessor(kn_in, kc_v, prune_r=prune_r)), ("est", clone(est))])
                            pipe.fit(itr_d[kn_in + kc_v], y_cen_tr[itr])
                            in_p[ite] = pipe.predict(ite_d[kn_in + kc_v])
                        sc = float(np.sqrt(mean_squared_error(y_cen_tr, in_p)))
                        if sc < best_sc_b:
                            best_sc_b, best_idx_b = sc, c_i

                    pipe_b = Pipeline([("pre", build_preprocessor(kn_v, kc_v, prune_r=prune_r)), ("est", clone(ests_out[best_idx_b]))])
                    pipe_b.fit(tr_m[kn_v + kc_v], y_cen_tr)
                    p_cen = np.asarray(pipe_b.predict(te[kn_v + kc_v]), float)
                    oof_cen[te_i] = p_cen

                    if rep_i == 0 and pname == "Materials_plus_Protocol" and fam in ("ExtraTrees", "SVR", "RandomForest", "XGBoost"):
                        joblib.dump({
                            "pipeline": pipe_b, "features": kn_v + kc_v, "num_cols": kn_v, "cat_cols": kc_v,
                            "train_multi_record_ids": tr_m["record_id"].tolist(),
                            "test_record_ids": te["record_id"].tolist(),
                            "train_idx": tr_i, "test_idx": te_i, "test_pred": p_cen,
                        }, save_t1b_dir / f"{fam}_fold{fold_idx+1}.joblib")

                oof_ph = np.maximum(np.expm1(oof_log), 0.0)
                a_lr2.append(r2_score(y_log, oof_log))
                a_lrmse.append(np.sqrt(mean_squared_error(y_log, oof_log)))
                a_pr2.append(r2_score(y_ph, oof_ph))
                a_prmse.append(np.sqrt(mean_squared_error(y_ph, oof_ph)))
                a_pmae.append(mean_absolute_error(y_ph, oof_ph))

                tmp = d209[["record_id", "paper_group", "protocol_signature", "is_pristine_or_host_control", "log1p_co_rate", "co_rate_umol_gcat_h"]].copy()
                tmp["pred_cen"] = oof_cen
                s_paper, per_paper = eval_group_ranking(tmp, "paper_group", "log1p_co_rate", "pred_cen", min_n=3, phys_col="co_rate_umol_gcat_h")
                s_proto, per_proto = eval_group_ranking(tmp, "protocol_signature", "log1p_co_rate", "pred_cen", min_n=3, phys_col="co_rate_umol_gcat_h")
                tmp_mod = tmp[tmp["is_pristine_or_host_control"].fillna(0) != 1.0].copy()
                s_mod, _ = eval_group_ranking(tmp_mod, "protocol_signature", "log1p_co_rate", "pred_cen", min_n=3, phys_col="co_rate_umol_gcat_h")
                b_paper_stats.append(s_paper)
                b_proto_stats.append(s_proto)
                b_modonly_stats.append(s_mod)

                if rep_i == 0:
                    rep1_t1a_pred = oof_log.copy()
                    rep1_t1b_pred = oof_cen.copy()
                    if pname == "Materials_plus_Protocol":
                        for idx_r in range(len(d209)):
                            t1a_oof_rep1_rows.append({
                                "family": fam, "record_id": d209.loc[idx_r, "record_id"],
                                "paper_group": d209.loc[idx_r, "paper_group"],
                                "actual_rate": y_ph[idx_r], "actual_log1p": y_log[idx_r],
                                "pred_log1p": oof_log[idx_r], "pred_rate": oof_ph[idx_r],
                            })
                            t1b_oof_rep1_rows.append({
                                "family": fam, "record_id": d209.loc[idx_r, "record_id"],
                                "paper_group": d209.loc[idx_r, "paper_group"],
                                "protocol_signature": d209.loc[idx_r, "protocol_signature"],
                                "is_pristine": d209.loc[idx_r, "is_pristine_or_host_control"],
                                "actual_rate": y_ph[idx_r], "actual_log1p": y_log[idx_r],
                                "pred_centered_score": oof_cen[idx_r],
                            })

            t1a_rows.append({
                "profile": pname, "family": fam,
                "log_r2_mean": float(np.mean(a_lr2)), "log_r2_sd": float(np.std(a_lr2)),
                "log_rmse_mean": float(np.mean(a_lrmse)),
                "phys_r2_mean": float(np.mean(a_pr2)), "phys_rmse_mean": float(np.mean(a_prmse)),
                "phys_mae_mean": float(np.mean(a_pmae)),
            })

            def _avg(lst, key):
                return float(np.mean([d[key] for d in lst]))

            row_b = {
                "profile": pname, "family": fam,
                "k_papers": b_paper_stats[0]["k_groups"],
                "paper_macro_rho": _avg(b_paper_stats, "macro_spearman_rho"),
                "paper_median_rho": _avg(b_paper_stats, "median_spearman_rho"),
                "paper_macro_tau": _avg(b_paper_stats, "macro_kendall_tau"),
                "paper_pair_acc": _avg(b_paper_stats, "macro_pairwise_acc"),
                "paper_ndcg3": _avg(b_paper_stats, "macro_ndcg_at_3"),
                "paper_top1": _avg(b_paper_stats, "top1_hit_rate"),
                "paper_top3": _avg(b_paper_stats, "best_in_top3_rate"),
                "paper_regret_log10": _avg(b_paper_stats, "mean_top1_regret_log10"),
                "k_proto_series": b_proto_stats[0]["k_groups"],
                "proto_macro_rho": _avg(b_proto_stats, "macro_spearman_rho"),
                "proto_median_rho": _avg(b_proto_stats, "median_spearman_rho"),
                "proto_macro_tau": _avg(b_proto_stats, "macro_kendall_tau"),
                "proto_pair_acc": _avg(b_proto_stats, "macro_pairwise_acc"),
                "proto_ndcg3": _avg(b_proto_stats, "macro_ndcg_at_3"),
                "proto_top1": _avg(b_proto_stats, "top1_hit_rate"),
                "proto_top3": _avg(b_proto_stats, "best_in_top3_rate"),
                "k_modonly_series": b_modonly_stats[0]["k_groups"],
                "modonly_macro_rho": _avg(b_modonly_stats, "macro_spearman_rho"),
                "modonly_pair_acc": _avg(b_modonly_stats, "macro_pairwise_acc"),
                "modonly_ndcg3": _avg(b_modonly_stats, "macro_ndcg_at_3"),
            }
            t1b_rows.append(row_b)
            print(
                f"  {fam:20s} | 1a logR2={np.mean(a_lr2):+.3f}±{np.std(a_lr2):.3f} | "
                f"1b proto(k={row_b['k_proto_series']}): med_rho={row_b['proto_median_rho']:+.3f} mean_rho={row_b['proto_macro_rho']:+.3f} "
                f"pairAcc={row_b['proto_pair_acc']:.3f} NDCG@3={row_b['proto_ndcg3']:.3f} top3={row_b['proto_top3']:.3f} | "
                f"modOnly(k={row_b['k_modonly_series']}): pairAcc={row_b['modonly_pair_acc']:.3f} NDCG@3={row_b['modonly_ndcg3']:.3f}",
                flush=True,
            )

    t1a_df = pd.DataFrame(t1a_rows)
    t1b_df = pd.DataFrame(t1b_rows)
    t1a_df.to_csv(RESULTS_DIR / "task1a_209_abs_lpo_summary.csv", index=False)
    t1b_df.to_csv(RESULTS_DIR / "task1b_209_centered_ranking_summary.csv", index=False)
    pd.DataFrame(t1a_oof_rep1_rows).to_csv(RESULTS_DIR / "task1a_209_rep1_oof_predictions.csv", index=False)
    t1b_oof_df = pd.DataFrame(t1b_oof_rep1_rows)
    t1b_oof_df.to_csv(RESULTS_DIR / "task1b_209_rep1_oof_predictions.csv", index=False)

    stat_tests = {}
    for fam in ["ExtraTrees", "SVR", "RandomForest", "XGBoost"]:
        sub = t1b_oof_df[t1b_oof_df["family"] == fam].copy()
        s_proto, per_proto = eval_group_ranking(sub, "protocol_signature", "actual_log1p", "pred_centered_score", min_n=3, phys_col="actual_rate")
        per_proto.to_csv(RESULTS_DIR / f"task1b_per_series_{fam}.csv", index=False)
        s_paper, per_paper = eval_group_ranking(sub, "paper_group", "actual_log1p", "pred_centered_score", min_n=3, phys_col="actual_rate")
        per_paper.to_csv(RESULTS_DIR / f"task1b_per_paper_{fam}.csv", index=False)
        stat_tests[fam] = {
            "identical_protocol_series": bootstrap_and_permutation_ranking(per_proto, sub, "protocol_signature", "actual_log1p"),
            "per_paper": bootstrap_and_permutation_ranking(per_paper, sub, "paper_group", "actual_log1p"),
        }
    (RESULTS_DIR / "task1b_bootstrap_permutation_tests.json").write_text(json.dumps(stat_tests, indent=2), encoding="utf-8")
    return {"task1a": t1a_df, "task1b": t1b_df, "stat_tests": stat_tests}


def run_task2_97(d97: pd.DataFrame) -> dict[str, Any]:
    """Task 2a (Within-Paper Nested CV) + Task 2b (Leave-Paper-Out Nested CV) on audited 97-row cohort."""
    print("\nTASK 2: 97-ROW / 18-PAPER CONTROL-RELATIVE", flush=True)
    assert not (set(d97.columns) & BANNED_COLUMNS), "Banned column detected in Task 2 data!"

    y_dy = d97["delta_log1p"].to_numpy(float)
    y_ph = d97["actual"].to_numpy(float)
    ctrl = d97["control_rate"].to_numpy(float)
    nocd = d97["is_zero_control_cdin2s4"].to_numpy(int) == 0

    series_fs_num = T2_SERIES_RAW_NUM + ["fs_series_scaled", "fs_series_scaled_sq", "fs_series_dist_mid"]

    wp_profiles = {
        "Series_metadata_only": (series_fs_num, T2_SERIES_CAT, True, None),
        "Protocol_only": (T2_PROTO_NUM, T2_PROTO_CAT, False, None),
        "Chem_Char_clean": (T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT, False, None),
        "Chem_Char_plus_Protocol": (T2_CHAR_NUM + T2_COMP_NUM + T2_PROTO_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT + T2_PROTO_CAT, False, None),
        "Full_clean_plus_Protocol": (series_fs_num + T2_CHAR_NUM + T2_COMP_NUM + T2_PROTO_NUM, T2_SERIES_CAT + T2_BROAD_CAT + T2_HIGHCARD_CAT + T2_PROTO_CAT, True, None),
        "Full_clean_plus_Protocol_pruned_r08": (series_fs_num + T2_CHAR_NUM + T2_COMP_NUM + T2_PROTO_NUM, T2_SERIES_CAT + T2_BROAD_CAT + T2_HIGHCARD_CAT + T2_PROTO_CAT, True, 0.8),
    }

    lpo_profiles = {
        "Protocol_only": (T2_PROTO_NUM, T2_PROTO_CAT, None),
        "Chem_Char_broad": (T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT, None),
        "Chem_Char_allcat": (T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT, None),
        "Chem_Char_plus_Protocol_broad": (T2_CHAR_NUM + T2_COMP_NUM + T2_PROTO_NUM, T2_BROAD_CAT + T2_PROTO_CAT, None),
        "Chem_Char_plus_Protocol_allcat": (T2_CHAR_NUM + T2_COMP_NUM + T2_PROTO_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT + T2_PROTO_CAT, None),
    }

    models_grid = get_model_grid(seed=20260926, fast_inner=True)
    ablation_fams = ["ExtraTrees", "SVR", "RandomForest", "XGBoost", "Ridge"]

    save_t2a_dir = MODELS_DIR / "task2a_within_paper"
    save_t2a_dir.mkdir(parents=True, exist_ok=True)

    wp_seeds = [20260926, 20260927, 20260928]
    base_dy_all, base_dy_nocd, base_ph_all, base_rmse_all = [], [], [], []
    for seed in wp_seeds:
        folds = make_within_paper_folds(d97["group"], 5, seed)
        sp_dy = np.zeros(len(d97))
        for tr_i, te_i in folds:
            pm = d97.iloc[tr_i].groupby("group")["delta_log1p"].mean()
            sp_dy[te_i] = d97.iloc[te_i]["group"].map(pm).to_numpy(float)
        sp_ph = np.maximum(np.expm1(np.log1p(ctrl) + sp_dy), 0.0)
        base_dy_all.append(r2_score(y_dy, sp_dy))
        base_dy_nocd.append(r2_score(y_dy[nocd], sp_dy[nocd]))
        base_ph_all.append(r2_score(y_ph, sp_ph))
        base_rmse_all.append(np.sqrt(mean_squared_error(y_ph, sp_ph)))
    print(f"Task 2a Baseline [same-paper mean]: dyR2={np.mean(base_dy_all):.3f} (noCd={np.mean(base_dy_nocd):.3f}), physR2={np.mean(base_ph_all):.3f} (RMSE={np.mean(base_rmse_all):.1f})", flush=True)

    t2a_rows = [{
        "profile": "Baseline", "family": "SamePaperTrainMean",
        "dy_r2_all": float(np.mean(base_dy_all)), "dy_r2_noCd": float(np.mean(base_dy_nocd)),
        "dy_rmse_noCd": float(np.sqrt(mean_squared_error(y_dy[nocd], sp_dy[nocd]))),
        "log_r2_all": float(r2_score(np.log1p(y_ph), np.log1p(sp_ph))),
        "phys_r2_all": float(np.mean(base_ph_all)), "phys_rmse_all": float(np.mean(base_rmse_all)),
        "phys_mae_all": float(mean_absolute_error(y_ph, sp_ph)),
        "phys_r2_noCd": float(r2_score(y_ph[nocd], sp_ph[nocd])),
        "phys_rmse_noCd": float(np.sqrt(mean_squared_error(y_ph[nocd], sp_ph[nocd]))),
        "phys_mae_noCd": float(mean_absolute_error(y_ph[nocd], sp_ph[nocd])),
        "train_phys_r2_foldavg": np.nan, "train_phys_r2_pooled": np.nan,
        "within_paper_med_rho": np.nan, "within_paper_pair_acc": np.nan,
    }]
    t2a_rep1_oof_rows = []
    t2a_rep1_train_rows = []

    for pname, (nc, cc, use_fs, prune_r) in wp_profiles.items():
        fam_list = list(models_grid.keys()) if pname == "Full_clean_plus_Protocol" else ablation_fams
        print(f"\n--- Task 2a Within-Paper Profile: {pname} ---", flush=True)
        for fam in fam_list:
            ests = models_grid[fam]
            acc = {k: [] for k in ["dy_all", "dy_nocd", "dy_rmse_nocd", "log_all", "ph_all", "rmse_all", "mae_all", "ph_nocd", "rmse_nocd", "mae_nocd", "tr_favg", "tr_pool", "med_rho", "pair_acc"]}

            for rep_i, seed in enumerate(wp_seeds):
                outer_folds = make_within_paper_folds(d97["group"], 5, seed)
                oof_dy = np.zeros(len(d97))
                oof_ph = np.zeros(len(d97))
                fold_tr_r2 = []
                pool_tr_y, pool_tr_p = [], []

                for fold_idx, (tr_i, te_i) in enumerate(outer_folds):
                    tr = d97.iloc[tr_i].reset_index(drop=True)
                    te = d97.iloc[te_i].reset_index(drop=True)
                    if use_fs:
                        tr, te = add_foldsafe_series_features(tr, te)
                    kn = [c for c in nc if c in tr.columns and tr[c].notna().mean() >= 0.15 and tr[c].nunique(dropna=True) > 1]
                    kc = [c for c in cc if c in tr.columns and tr[c].nunique(dropna=True) > 1]
                    inner_folds = list(KFold(n_splits=3, shuffle=True, random_state=seed + 100 + fold_idx).split(tr))

                    best_est, best_sc = ests[0], np.inf
                    for est in ests:
                        in_p = np.zeros(len(tr))
                        for itr, ite in inner_folds:
                            itr_d = tr.iloc[itr].reset_index(drop=True)
                            ite_d = tr.iloc[ite].reset_index(drop=True)
                            if use_fs:
                                itr_d, ite_d = add_foldsafe_series_features(itr_d, ite_d)
                            kn_in = [c for c in kn if itr_d[c].notna().any()]
                            pipe = Pipeline([("pre", build_preprocessor(kn_in, kc, prune_r=prune_r)), ("est", clone(est))])
                            pipe.fit(itr_d[kn_in + kc], itr_d["delta_log1p"].to_numpy(float))
                            in_p[ite] = pipe.predict(ite_d[kn_in + kc])
                        sc = float(np.sqrt(mean_squared_error(tr["delta_log1p"].to_numpy(float), in_p)))
                        if sc < best_sc:
                            best_sc, best_est = sc, est

                    pipe = Pipeline([("pre", build_preprocessor(kn, kc, prune_r=prune_r)), ("est", clone(best_est))])
                    pipe.fit(tr[kn + kc], tr["delta_log1p"].to_numpy(float))
                    lo, hi = float(tr["delta_log1p"].min()) - 0.25, float(tr["delta_log1p"].max()) + 0.25
                    raw_dy = np.asarray(pipe.predict(te[kn + kc]), float)
                    p_dy = np.clip(raw_dy, lo, hi)
                    p_ph = np.maximum(np.expm1(np.log1p(te["control_rate"].to_numpy(float)) + p_dy), 0.0)
                    oof_dy[te_i] = p_dy
                    oof_ph[te_i] = p_ph

                    tr_dy = np.clip(np.asarray(pipe.predict(tr[kn + kc]), float), lo, hi)
                    tr_ph = np.maximum(np.expm1(np.log1p(tr["control_rate"].to_numpy(float)) + tr_dy), 0.0)
                    fold_tr_r2.append(r2_score(tr["actual"].to_numpy(float), tr_ph))
                    pool_tr_y.extend(tr["actual"].to_numpy(float).tolist())
                    pool_tr_p.extend(tr_ph.tolist())

                    if rep_i == 0 and pname == "Full_clean_plus_Protocol":
                        for k_tr in range(len(tr)):
                            t2a_rep1_train_rows.append({
                                "family": fam, "outer_fold": fold_idx + 1,
                                "record_id": tr.loc[k_tr, "record_id"],
                                "actual": float(tr.loc[k_tr, "actual"]),
                                "pred_rate": float(tr_ph[k_tr]),
                                "actual_dy": float(tr.loc[k_tr, "delta_log1p"]),
                                "pred_dy": float(tr_dy[k_tr]),
                            })
                        if fam in ("SVR", "ExtraTrees", "RandomForest", "XGBoost"):
                            joblib.dump({
                                "pipeline": pipe, "features": kn + kc, "num_cols": kn, "cat_cols": kc,
                                "lo_clip": lo, "hi_clip": hi, "train_df": tr, "test_df": te,
                                "train_idx": tr_i, "test_idx": te_i,
                                "test_raw_dy": raw_dy, "test_clipped_dy": p_dy, "test_pred_rate": p_ph,
                            }, save_t2a_dir / f"{fam}_fold{fold_idx+1}.joblib")

                acc["dy_all"].append(r2_score(y_dy, oof_dy))
                acc["dy_nocd"].append(r2_score(y_dy[nocd], oof_dy[nocd]))
                acc["dy_rmse_nocd"].append(np.sqrt(mean_squared_error(y_dy[nocd], oof_dy[nocd])))
                acc["log_all"].append(r2_score(np.log1p(y_ph), np.log1p(oof_ph)))
                acc["ph_all"].append(r2_score(y_ph, oof_ph))
                acc["rmse_all"].append(np.sqrt(mean_squared_error(y_ph, oof_ph)))
                acc["mae_all"].append(mean_absolute_error(y_ph, oof_ph))
                acc["ph_nocd"].append(r2_score(y_ph[nocd], oof_ph[nocd]))
                acc["rmse_nocd"].append(np.sqrt(mean_squared_error(y_ph[nocd], oof_ph[nocd])))
                acc["mae_nocd"].append(mean_absolute_error(y_ph[nocd], oof_ph[nocd]))
                acc["tr_favg"].append(float(np.mean(fold_tr_r2)))
                acc["tr_pool"].append(float(r2_score(pool_tr_y, pool_tr_p)))

                tmp = d97[["group", "delta_log1p", "actual"]].copy()
                tmp["pred_dy"] = oof_dy
                rk, _ = eval_group_ranking(tmp, "group", "delta_log1p", "pred_dy", min_n=3, phys_col="actual")
                acc["med_rho"].append(rk["median_spearman_rho"])
                acc["pair_acc"].append(rk["macro_pairwise_acc"])

                if rep_i == 0 and pname == "Full_clean_plus_Protocol":
                    for idx_r in range(len(d97)):
                        t2a_rep1_oof_rows.append({
                            "family": fam, "record_id": d97.loc[idx_r, "record_id"],
                            "group": d97.loc[idx_r, "group"],
                            "strategy_family": d97.loc[idx_r, "strategy_family"],
                            "modifier_family": d97.loc[idx_r, "modifier_family"],
                            "is_zero_control_cdin2s4": int(d97.loc[idx_r, "is_zero_control_cdin2s4"]),
                            "control_rate": float(ctrl[idx_r]),
                            "actual": float(y_ph[idx_r]), "pred_rate": float(oof_ph[idx_r]),
                            "actual_dy": float(y_dy[idx_r]), "pred_dy": float(oof_dy[idx_r]),
                        })

            row = {
                "profile": pname, "family": fam,
                "dy_r2_all": float(np.mean(acc["dy_all"])), "dy_r2_noCd": float(np.mean(acc["dy_nocd"])),
                "dy_rmse_noCd": float(np.mean(acc["dy_rmse_nocd"])),
                "log_r2_all": float(np.mean(acc["log_all"])),
                "phys_r2_all": float(np.mean(acc["ph_all"])), "phys_rmse_all": float(np.mean(acc["rmse_all"])),
                "phys_mae_all": float(np.mean(acc["mae_all"])),
                "phys_r2_noCd": float(np.mean(acc["ph_nocd"])), "phys_rmse_noCd": float(np.mean(acc["rmse_nocd"])),
                "phys_mae_noCd": float(np.mean(acc["mae_nocd"])),
                "train_phys_r2_foldavg": float(np.mean(acc["tr_favg"])),
                "train_phys_r2_pooled": float(np.mean(acc["tr_pool"])),
                "within_paper_med_rho": float(np.mean(acc["med_rho"])),
                "within_paper_pair_acc": float(np.mean(acc["pair_acc"])),
            }
            t2a_rows.append(row)
            print(
                f"  {fam:20s} | dyR2={row['dy_r2_all']:+.3f} (noCd={row['dy_r2_noCd']:+.3f}) | logR2={row['log_r2_all']:+.3f} | "
                f"physR2={row['phys_r2_all']:+.3f} (noCd={row['phys_r2_noCd']:+.3f}, RMSE={row['phys_rmse_all']:5.1f}) | med_rho={row['within_paper_med_rho']:+.3f}",
                flush=True,
            )

    t2a_df = pd.DataFrame(t2a_rows)
    t2a_df.to_csv(RESULTS_DIR / "task2a_97_within_paper_summary.csv", index=False)
    pd.DataFrame(t2a_rep1_oof_rows).to_csv(RESULTS_DIR / "task2a_97_rep1_oof_predictions.csv", index=False)
    pd.DataFrame(t2a_rep1_train_rows).to_csv(RESULTS_DIR / "task2a_97_rep1_train_predictions.csv", index=False)

    lpo_seeds = [20260926, 20260927, 20260928]
    t2b_rows = [
        {
            "profile": "Baseline", "family": "MeasuredControl_delta0",
            "dy_r2_all": float(r2_score(y_dy, np.zeros_like(y_dy))),
            "dy_r2_noCd": float(r2_score(y_dy[nocd], np.zeros(nocd.sum()))),
            "log_r2_all": float(r2_score(np.log1p(y_ph), np.log1p(ctrl))),
            "phys_r2_all": float(r2_score(y_ph, ctrl)),
            "phys_rmse_all": float(np.sqrt(mean_squared_error(y_ph, ctrl))),
            "phys_mae_all": float(mean_absolute_error(y_ph, ctrl)),
            "phys_r2_noCd": float(r2_score(y_ph[nocd], ctrl[nocd])),
            "lpo_mean_rho": np.nan, "lpo_pair_acc": np.nan,
        },
    ]
    med_ph_r2, med_rmse, med_log_r2, med_dy_r2, med_dy_nocd, med_ph_nocd = [], [], [], [], [], []
    for seed in lpo_seeds:
        folds = make_shuffled_group_folds(d97["group"], 5, seed)
        p_dy = np.zeros(len(d97))
        for tr_i, te_i in folds:
            p_dy[te_i] = float(np.median(y_dy[tr_i]))
        p_ph = np.maximum(np.expm1(np.log1p(ctrl) + p_dy), 0.0)
        med_dy_r2.append(r2_score(y_dy, p_dy))
        med_dy_nocd.append(r2_score(y_dy[nocd], p_dy[nocd]))
        med_log_r2.append(r2_score(np.log1p(y_ph), np.log1p(p_ph)))
        med_ph_r2.append(r2_score(y_ph, p_ph))
        med_rmse.append(np.sqrt(mean_squared_error(y_ph, p_ph)))
        med_ph_nocd.append(r2_score(y_ph[nocd], p_ph[nocd]))
    t2b_rows.append({
        "profile": "Baseline", "family": "TrainMedianDelta",
        "dy_r2_all": float(np.mean(med_dy_r2)), "dy_r2_noCd": float(np.mean(med_dy_nocd)),
        "log_r2_all": float(np.mean(med_log_r2)),
        "phys_r2_all": float(np.mean(med_ph_r2)), "phys_rmse_all": float(np.mean(med_rmse)),
        "phys_mae_all": float(mean_absolute_error(y_ph, p_ph)),
        "phys_r2_noCd": float(np.mean(med_ph_nocd)),
        "lpo_mean_rho": np.nan, "lpo_pair_acc": np.nan,
    })

    for pname, (nc, cc, prune_r) in lpo_profiles.items():
        fam_list = list(models_grid.keys()) if pname == "Chem_Char_plus_Protocol_broad" else ablation_fams
        print(f"\n--- Task 2b Leave-Paper-Out Profile: {pname} ---", flush=True)
        for fam in fam_list:
            ests = models_grid[fam]
            acc = {k: [] for k in ["dy_all", "dy_nocd", "log_all", "ph_all", "rmse_all", "mae_all", "ph_nocd", "rho", "pa"]}
            for seed in lpo_seeds:
                outer_folds = make_shuffled_group_folds(d97["group"], 5, seed)
                oof_dy = np.zeros(len(d97))
                oof_ph = np.zeros(len(d97))
                for fold_idx, (tr_i, te_i) in enumerate(outer_folds):
                    tr = d97.iloc[tr_i].reset_index(drop=True)
                    te = d97.iloc[te_i].reset_index(drop=True)
                    kn = [c for c in nc if c in tr.columns and tr[c].notna().mean() >= 0.15 and tr[c].nunique(dropna=True) > 1]
                    kc = [c for c in cc if c in tr.columns and tr[c].nunique(dropna=True) > 1]
                    inner_folds = make_shuffled_group_folds(tr["group"], 3, seed + 100 + fold_idx)
                    best_est, best_sc = ests[0], np.inf
                    for est in ests:
                        in_p = np.zeros(len(tr))
                        for itr, ite in inner_folds:
                            itr_d, ite_d = tr.iloc[itr], tr.iloc[ite]
                            kn_in = [c for c in kn if itr_d[c].notna().any()]
                            pipe = Pipeline([("pre", build_preprocessor(kn_in, kc, prune_r=prune_r)), ("est", clone(est))])
                            pipe.fit(itr_d[kn_in + kc], itr_d["delta_log1p"].to_numpy(float))
                            in_p[ite] = pipe.predict(ite_d[kn_in + kc])
                        sc = float(np.sqrt(mean_squared_error(tr["delta_log1p"].to_numpy(float), in_p)))
                        if sc < best_sc:
                            best_sc, best_est = sc, est
                    pipe = Pipeline([("pre", build_preprocessor(kn, kc, prune_r=prune_r)), ("est", clone(best_est))])
                    pipe.fit(tr[kn + kc], tr["delta_log1p"].to_numpy(float))
                    lo, hi = float(tr["delta_log1p"].min()) - 0.25, float(tr["delta_log1p"].max()) + 0.25
                    p_dy = np.clip(np.asarray(pipe.predict(te[kn + kc]), float), lo, hi)
                    p_ph = np.maximum(np.expm1(np.log1p(te["control_rate"].to_numpy(float)) + p_dy), 0.0)
                    oof_dy[te_i] = p_dy
                    oof_ph[te_i] = p_ph

                acc["dy_all"].append(r2_score(y_dy, oof_dy))
                acc["dy_nocd"].append(r2_score(y_dy[nocd], oof_dy[nocd]))
                acc["log_all"].append(r2_score(np.log1p(y_ph), np.log1p(oof_ph)))
                acc["ph_all"].append(r2_score(y_ph, oof_ph))
                acc["rmse_all"].append(np.sqrt(mean_squared_error(y_ph, oof_ph)))
                acc["mae_all"].append(mean_absolute_error(y_ph, oof_ph))
                acc["ph_nocd"].append(r2_score(y_ph[nocd], oof_ph[nocd]))
                tmp = d97[["group", "delta_log1p", "actual"]].copy()
                tmp["pred_dy"] = oof_dy
                rk, _ = eval_group_ranking(tmp, "group", "delta_log1p", "pred_dy", min_n=3, phys_col="actual")
                acc["rho"].append(rk["macro_spearman_rho"])
                acc["pa"].append(rk["macro_pairwise_acc"])

            row = {
                "profile": pname, "family": fam,
                "dy_r2_all": float(np.mean(acc["dy_all"])), "dy_r2_noCd": float(np.mean(acc["dy_nocd"])),
                "log_r2_all": float(np.mean(acc["log_all"])),
                "phys_r2_all": float(np.mean(acc["ph_all"])), "phys_rmse_all": float(np.mean(acc["rmse_all"])),
                "phys_mae_all": float(np.mean(acc["mae_all"])),
                "phys_r2_noCd": float(np.mean(acc["ph_nocd"])),
                "lpo_mean_rho": float(np.mean(acc["rho"])), "lpo_pair_acc": float(np.mean(acc["pa"])),
            }
            t2b_rows.append(row)
            print(
                f"  {fam:20s} | dyR2={row['dy_r2_all']:+.3f} (noCd={row['dy_r2_noCd']:+.3f}) | logR2={row['log_r2_all']:+.3f} | "
                f"physR2={row['phys_r2_all']:+.3f} (noCd={row['phys_r2_noCd']:+.3f}) | LPO rank pairAcc={row['lpo_pair_acc']:.3f}",
                flush=True,
            )

    t2b_df = pd.DataFrame(t2b_rows)
    t2b_df.to_csv(RESULTS_DIR / "task2b_97_lpo_summary.csv", index=False)
    return {"task2a": t2a_df, "task2b": t2b_df}


def run_all_modeling() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    d97 = pd.read_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv")
    run_task1_209(d209)
    run_task2_97(d97)
    print("\nAll nested-CV modeling tasks completed and saved cleanly.", flush=True)


if __name__ == "__main__":
    run_all_modeling()
