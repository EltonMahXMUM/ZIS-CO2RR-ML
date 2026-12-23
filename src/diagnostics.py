"""Unsupervised literature-space diagnostics and correlation analysis.

Computes pairwise-complete Pearson and Spearman matrices, PCA explained variance and
loading norms, sample-to-component dimensionality ratios, and k-nearest-neighbor
reporting-source clustering purity in PCA and t-SNE embeddings.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_curation import (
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
)

RESULTS_DIR = RELEASE_ROOT / "results" / "diagnostics"


def pairwise_corr_matrices(df: pd.DataFrame, cols: list[str], method: str = "pearson") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute pairwise-complete correlation matrix and integer support count matrix without imputation."""
    cols = [c for c in cols if c in df.columns]
    n_c = len(cols)
    r_mat = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    n_mat = pd.DataFrame(0, index=cols, columns=cols, dtype=int)
    vals = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in cols}
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            mask = np.isfinite(vals[c1]) & np.isfinite(vals[c2])
            cnt = int(mask.sum())
            n_mat.iloc[i, j] = cnt
            if i == j and cnt >= 2 and np.nanstd(vals[c1][mask]) > 0:
                r_mat.iloc[i, j] = 1.0
            elif cnt >= 3 and np.nanstd(vals[c1][mask]) > 0 and np.nanstd(vals[c2][mask]) > 0:
                if method == "pearson":
                    r_mat.iloc[i, j] = float(pearsonr(vals[c1][mask], vals[c2][mask]).statistic)
                else:
                    r_mat.iloc[i, j] = float(spearmanr(vals[c1][mask], vals[c2][mask]).statistic)
    return r_mat, n_mat


def prune_collinear_matrix(X: np.ndarray, names: list[str], threshold: float = 0.8) -> tuple[np.ndarray, list[str], list[str]]:
    """Remove zero-variance columns and one column from any pair with |Pearson r| > threshold (Zhang et al. 2024)."""
    if X.shape[1] == 0:
        return X, [], []
    corr = np.abs(np.corrcoef(X, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    keep_idx: list[int] = []
    dropped: list[str] = []
    for i in range(X.shape[1]):
        if any(corr[i, j] > threshold for j in keep_idx):
            dropped.append(names[i])
        else:
            keep_idx.append(i)
    return X[:, keep_idx], [names[i] for i in keep_idx], dropped


def encode_standardized_matrix(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], min_obs_frac: float = 0.2) -> tuple[np.ndarray, list[str]]:
    """Exploratory-only standardized encoding for PCA/t-SNE diagnostics (NOT reused in predictive CV)."""
    keep_num = [c for c in num_cols if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().mean() >= min_obs_frac and pd.to_numeric(df[c], errors="coerce").nunique(dropna=True) > 1]
    keep_cat = [c for c in cat_cols if c in df.columns and df[c].nunique(dropna=True) > 1]
    trans = []
    if keep_num:
        trans.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), keep_num))
    if keep_cat:
        trans.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unreported")), ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=False)), ("sc", StandardScaler())]), keep_cat))
    ct = ColumnTransformer(trans, remainder="drop")
    pipe = Pipeline([("ct", ct), ("var", VarianceThreshold(0.0))])
    X = pipe.fit_transform(df[keep_num + keep_cat])
    raw_names = ct.get_feature_names_out()
    mask = pipe.named_steps["var"].get_support()
    names = [str(n).replace("num__", "").replace("cat__", "") for n, m in zip(raw_names, mask) if m]
    return np.asarray(X, float), names


def knn_source_purity(coords: np.ndarray, groups: np.ndarray, k: int = 5) -> dict[str, float]:
    """Fraction of k nearest neighbors in embedding space that share the exact same reporting paper."""
    g = np.asarray(groups)
    counts = pd.Series(g).value_counts()
    elig = np.array([counts[x] >= 2 for x in g])
    if elig.sum() < 5:
        return {"knn_same_paper_purity": np.nan, "random_expected_purity": np.nan, "n_eligible": 0}
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coords))).fit(coords)
    _, idxs = nn.kneighbors(coords[elig])
    purities = []
    for row_i, nbrs in zip(np.flatnonzero(elig), idxs):
        nbrs = [j for j in nbrs if j != row_i][:k]
        purities.append(float(np.mean(g[nbrs] == g[row_i])))
    total = len(g)
    exp_pur = float(np.mean([(counts[g[i]] - 1) / (total - 1) for i in np.flatnonzero(elig)]))
    return {
        "knn_same_paper_purity": round(float(np.mean(purities)), 4),
        "random_expected_purity": round(exp_pur, 4),
        "enrichment_ratio": round(float(np.mean(purities)) / max(exp_pur, 1e-9), 2),
        "n_eligible": int(elig.sum()),
    }


def run_diagnostics() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    d97 = pd.read_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv")

    summary: dict[str, Any] = {}

    char6_209 = ["co_rate_umol_gcat_h", "log1p_co_rate", "bet_m2_g", "bandgap_ev", "nanosheet_thickness_nm", "pore_size_nm", "pore_volume_cm3_g"]
    char6_97 = ["actual", "delta_log1p", "bet_m2_g", "bandgap_ev", "nanosheet_thickness_nm", "pore_size_nm", "pore_volume_cm3_g"]
    full_num_97 = [
        "actual", "delta_log1p", "bet_m2_g", "bandgap_ev", "nanosheet_thickness_nm",
        "pore_size_nm", "pore_volume_cm3_g", "candidate_loading_fraction",
        "zis_electronegativity_mismatch", "loading_weighted_en_mismatch_clean",
        "modifier_magpie_mean_electronegativity", "modifier_magpie_mean_nvalence",
        "catalyst_concentration_g_l", "reaction_duration_h",
    ]
    for tag, df, cols in [
        ("cohort209_char", d209, char6_209),
        ("cohort97_char", d97, char6_97),
        ("cohort97_full_clean", d97, full_num_97),
    ]:
        for meth in ("pearson", "spearman"):
            r_mat, n_mat = pairwise_corr_matrices(df, cols, method=meth)
            r_mat.to_csv(RESULTS_DIR / f"{tag}_{meth}_r.csv")
            n_mat.to_csv(RESULTS_DIR / f"{tag}_{meth}_n.csv")

    dof_rows = []
    configs = [
        ("cohort209_full_mat_proto", d209, "paper_group", "log1p_co_rate", "co_rate_umol_gcat_h", T1_PHYS_NUM + T1_COMP_NUM + T1_PROTO_NUM, T1_MAT_CAT + T1_PROTO_CAT),
        ("cohort209_materials_only", d209, "paper_group", "log1p_co_rate", "co_rate_umol_gcat_h", T1_PHYS_NUM + T1_COMP_NUM, T1_MAT_CAT),
        ("cohort97_clean_mat_proto", d97, "group", "delta_log1p", "actual", T2_CHAR_NUM + T2_COMP_NUM + T2_PROTO_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT + T2_PROTO_CAT),
        ("cohort97_materials_only", d97, "group", "delta_log1p", "actual", T2_CHAR_NUM + T2_COMP_NUM, T2_BROAD_CAT + T2_HIGHCARD_CAT),
    ]

    for cname, df, gcol, y_trans, y_phys, nc, cc in configs:
        X_raw, names_raw = encode_standardized_matrix(df, nc, cc)
        X_pruned, names_pruned, dropped = prune_collinear_matrix(X_raw, names_raw, threshold=0.8)

        for variant, X_use, f_names in [("unpruned", X_raw, names_raw), ("pruned_r08", X_pruned, names_pruned)]:
            pca = PCA(random_state=42).fit(X_use)
            cumvar = np.cumsum(pca.explained_variance_ratio_)
            n_pc80 = int(np.searchsorted(cumvar, 0.80) + 1)
            n_pc90 = int(np.searchsorted(cumvar, 0.90) + 1)
            n_samples = int(len(df))
            dof_rows.append({
                "dataset": cname,
                "variant": variant,
                "n_samples": n_samples,
                "n_papers": int(df[gcol].nunique()),
                "n_encoded_features": int(X_use.shape[1]),
                "n_pc_80pct": n_pc80,
                "n_pc_90pct": n_pc90,
                "ten_x_pc80_rule": int(10 * n_pc80),
                "sample_to_pc80_ratio": round(n_samples / max(n_pc80, 1), 2),
                "pc1_var_pct": round(float(pca.explained_variance_ratio_[0] * 100), 2),
                "pc2_var_pct": round(float(pca.explained_variance_ratio_[1] * 100), 2),
            })

            if variant == "pruned_r08":
                scree = pd.DataFrame({
                    "pc": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                    "single_explained_variance_pct": pca.explained_variance_ratio_ * 100.0,
                    "cumulative_explained_variance_pct": cumvar * 100.0,
                })
                scree.to_csv(RESULTS_DIR / f"pca_scree_{cname}.csv", index=False)

                loadings = pd.DataFrame({
                    "feature": f_names,
                    "pc1_loading": pca.components_[0],
                    "pc2_loading": pca.components_[1],
                    "loading_norm_pc12": np.hypot(pca.components_[0], pca.components_[1]),
                }).sort_values("loading_norm_pc12", ascending=False)
                loadings.to_csv(RESULTS_DIR / f"pca_loadings_{cname}.csv", index=False)

                Z_pca = pca.transform(X_use)
                perp = min(20, max(5, len(df) // 8))
                tsne = TSNE(n_components=2, perplexity=perp, learning_rate="auto", init="pca", random_state=42, max_iter=1000)
                Z_tsne = tsne.fit_transform(Z_pca[:, :min(n_pc90, Z_pca.shape[1])])

                paper_order = df[gcol].value_counts().index.tolist()
                paper_rank = {p: i + 1 for i, p in enumerate(paper_order)}
                embed = pd.DataFrame({
                    "record_id": df["record_id"].values,
                    "paper_group": df[gcol].values,
                    "source_paper_id": [paper_rank[p] for p in df[gcol]],
                    "protocol_family": df["protocol_family"].fillna("unreported").values if "protocol_family" in df.columns else "unreported",
                    "strategy_family": df["strategy_family"].fillna("unreported").values if "strategy_family" in df.columns else "unreported",
                    "activity_transformed": pd.to_numeric(df[y_trans], errors="coerce").values,
                    "activity_physical": pd.to_numeric(df[y_phys], errors="coerce").values,
                    "pc1": Z_pca[:, 0],
                    "pc2": Z_pca[:, 1],
                    "tsne_1": Z_tsne[:, 0],
                    "tsne_2": Z_tsne[:, 1],
                })
                embed.to_csv(RESULTS_DIR / f"embedding_pca_tsne_{cname}.csv", index=False)

                pur_pca = knn_source_purity(Z_pca[:, :2], df[gcol].values, k=5)
                pur_tsne = knn_source_purity(Z_tsne, df[gcol].values, k=5)
                pur_full = knn_source_purity(X_use, df[gcol].values, k=5)
                summary[cname] = {
                    "n_samples": n_samples,
                    "n_features_unpruned": int(X_raw.shape[1]),
                    "n_features_pruned_r08": int(X_use.shape[1]),
                    "n_dropped_collinear": len(dropped),
                    "n_pc_80pct": n_pc80,
                    "ten_x_pc80_rule": int(10 * n_pc80),
                    "pca2_source_purity_k5": pur_pca,
                    "tsne2_source_purity_k5": pur_tsne,
                    "full_feature_space_source_purity_k5": pur_full,
                }

    dof_df = pd.DataFrame(dof_rows)
    dof_df.to_csv(RESULTS_DIR / "zhang2024_dimensionality_dof_audit.csv", index=False)
    (RESULTS_DIR / "diagnostics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(dof_df.to_string(index=False))
    print("\nSource-clustering purity summary:")
    for k, v in summary.items():
        print(f"  {k}: tSNE k=5 purity={v['tsne2_source_purity_k5']['knn_same_paper_purity']:.3f} vs random={v['tsne2_source_purity_k5']['random_expected_purity']:.3f} ({v['tsne2_source_purity_k5']['enrichment_ratio']}x)")
    return summary


if __name__ == "__main__":
    run_diagnostics()
