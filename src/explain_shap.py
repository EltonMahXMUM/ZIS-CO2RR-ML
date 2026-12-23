"""Held-out SHAP attribution on serialized outer-fold fitted pipelines.

Computes TreeSHAP and KernelSHAP directly on saved outer-fold estimators without refitting,
verifies prediction-replay consistency (< 1e-6) and additivity (< 1e-4), aggregates
transformed columns back to source variables, and summarizes paper-balanced category effects.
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
import shap

from data_curation import (
    CURATED_DIR,
    RELEASE_ROOT,
    T1_MAT_CAT,
    T1_PROTO_CAT,
    T2_BROAD_CAT,
    T2_HIGHCARD_CAT,
    T2_PROTO_CAT,
    T2_SERIES_CAT,
)

MODELS_DIR = RELEASE_ROOT / "results" / "saved_models"
SHAP_DIR = RELEASE_ROOT / "results" / "shap"

ALL_CATEGORICALS = set(
    T1_MAT_CAT + T1_PROTO_CAT + T2_BROAD_CAT + T2_HIGHCARD_CAT + T2_PROTO_CAT + T2_SERIES_CAT
)


def map_transformed_to_source(transformed_names: list[str], num_cols: list[str], cat_cols: list[str]) -> list[str]:
    """Map sklearn ColumnTransformer feature names back to exact source columns."""
    num_sorted = sorted(num_cols, key=len, reverse=True)
    cat_sorted = sorted(cat_cols, key=len, reverse=True)
    mapped: list[str] = []
    for raw in transformed_names:
        name = str(raw)
        if name.startswith("num__missingindicator_"):
            body = name[len("num__missingindicator_"):]
            hit = next((c for c in num_sorted if body == c), body)
            mapped.append(hit)
        elif name.startswith("num__"):
            body = name[len("num__"):]
            hit = next((c for c in num_sorted if body == c), body)
            mapped.append(hit)
        elif name.startswith("cat__"):
            body = name[len("cat__"):]
            hit = next((c for c in cat_sorted if body == c or body.startswith(c + "_")), body)
            mapped.append(hit)
        else:
            mapped.append(name)
    return mapped


def get_pipeline_feature_names(pipe) -> list[str]:
    pre = pipe.named_steps["pre"]
    ct = pre.named_steps["ct"]
    names = list(ct.get_feature_names_out())
    if "var" in pre.named_steps:
        mask = pre.named_steps["var"].get_support()
        names = [n for n, m in zip(names, mask) if m]
    if "collinear" in pre.named_steps:
        names = list(pre.named_steps["collinear"].get_feature_names_out(names))
    return [str(n) for n in names]


def explain_saved_folds(
    task_name: str,
    family: str,
    fold_dir: Path,
    full_df: pd.DataFrame,
    id_col: str,
    target_unit: str,
    use_kernel_for_svr: bool = True,
) -> dict[str, Any]:
    """Run exact-replay held-out SHAP across all 5 saved outer folds for one task/family."""
    rng = np.random.default_rng(20261204)
    all_source_shap_rows: list[dict[str, Any]] = []
    replay_diffs: list[float] = []
    add_diffs: list[float] = []
    n_explained = 0

    for fold in range(1, 6):
        f_path = fold_dir / f"{family}_fold{fold}.joblib"
        if not f_path.exists():
            continue
        bundle = joblib.load(f_path)
        pipe = bundle["pipeline"]
        features = bundle["features"]
        num_cols = bundle["num_cols"]
        cat_cols = bundle["cat_cols"]

        if "train_df" in bundle and "test_df" in bundle:
            tr_df = bundle["train_df"].reset_index(drop=True)
            te_df = bundle["test_df"].reset_index(drop=True)
        else:
            te_df = full_df.iloc[bundle["test_idx"]].reset_index(drop=True)
            if "train_multi_record_ids" in bundle:
                tr_ids = set(bundle["train_multi_record_ids"])
                tr_df = full_df[full_df[id_col].isin(tr_ids)].reset_index(drop=True)
            else:
                tr_df = full_df.iloc[bundle["train_idx"]].reset_index(drop=True)

        pre = pipe.named_steps["pre"]
        est = pipe.named_steps["est"]
        X_tr_t = np.asarray(pre.transform(tr_df[features]), dtype=float)
        X_te_t = np.asarray(pre.transform(te_df[features]), dtype=float)
        raw_pred = np.asarray(est.predict(X_te_t), dtype=float)

        saved_key = "test_raw_dy" if "test_raw_dy" in bundle else ("test_raw_pred" if "test_raw_pred" in bundle else "test_pred")
        saved_pred = np.asarray(bundle[saved_key], dtype=float)
        fold_replay_diff = np.abs(raw_pred - saved_pred)
        replay_diffs.extend(fold_replay_diff.tolist())

        if family in ("ExtraTrees", "RandomForest", "XGBoost", "HistGradientBoosting"):
            explainer = shap.TreeExplainer(est)
            sv = np.asarray(explainer.shap_values(X_te_t), dtype=float)
            ev = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        elif family == "SVR" and use_kernel_for_svr:
            bg = shap.kmeans(X_tr_t, min(40, len(X_tr_t))) if len(X_tr_t) > 50 else X_tr_t
            explainer = shap.KernelExplainer(est.predict, bg)
            sv = np.asarray(explainer.shap_values(X_te_t, nsamples=250, l1_reg=False, silent=True), dtype=float)
            ev = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        else:
            continue

        add_err = np.abs((ev + sv.sum(axis=1)) - raw_pred)
        add_diffs.extend(add_err.tolist())

        t_names = get_pipeline_feature_names(pipe)
        src_map = map_transformed_to_source(t_names, num_cols, cat_cols)

        p05_p95: dict[str, tuple[float, float]] = {}
        for col in num_cols:
            vals = pd.to_numeric(tr_df[col], errors="coerce").dropna().to_numpy(float)
            if len(vals) >= 2:
                lo, hi = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
                p05_p95[col] = (lo, hi if hi > lo else lo + 1.0)
            else:
                p05_p95[col] = (0.0, 1.0)

        unique_srcs = list(dict.fromkeys(src_map))
        src_to_idxs = {s: [i for i, m in enumerate(src_map) if m == s] for s in unique_srcs}

        for row_pos in range(len(te_df)):
            rid = te_df.loc[row_pos, id_col]
            n_explained += 1
            for src in unique_srcs:
                s_val = float(sv[row_pos, src_to_idxs[src]].sum())
                is_cat = src in ALL_CATEGORICALS or src in cat_cols
                raw_v = te_df.loc[row_pos, src] if src in te_df.columns else np.nan
                if is_cat:
                    is_grey = 1
                    color_norm = np.nan
                    raw_num = np.nan
                    raw_str = "unreported" if pd.isna(raw_v) else str(raw_v)
                else:
                    raw_num = float(pd.to_numeric(raw_v, errors="coerce"))
                    if np.isnan(raw_num):
                        is_grey = 1
                        color_norm = np.nan
                        raw_str = "missing"
                    else:
                        is_grey = 0
                        lo, hi = p05_p95.get(src, (0.0, 1.0))
                        color_norm = float(np.clip((raw_num - lo) / (hi - lo), 0.0, 1.0))
                        raw_str = f"{raw_num:.6g}"
                all_source_shap_rows.append({
                    "task": task_name,
                    "family": family,
                    "outer_fold": fold,
                    "record_id": rid,
                    "source_feature": src,
                    "feature_is_categorical": int(is_cat),
                    "is_grey_point": int(is_grey),
                    "raw_value_num": raw_num,
                    "raw_value_label": raw_str,
                    "color_value_0_to_1": color_norm,
                    "shap_value": s_val,
                    "base_value": ev,
                    "raw_model_output": float(raw_pred[row_pos]),
                    "saved_model_output": float(saved_pred[row_pos]),
                    "replay_abs_diff": float(fold_replay_diff[row_pos]),
                    "additivity_abs_diff": float(add_err[row_pos]),
                })

    long_df = pd.DataFrame(all_source_shap_rows)
    if long_df.empty:
        return {"status": "skipped"}

    imp = (
        long_df.groupby(["source_feature", "feature_is_categorical"], as_index=False)
        .agg(
            mean_abs_shap=("shap_value", lambda x: float(np.mean(np.abs(x)))),
            mean_signed_shap=("shap_value", "mean"),
            std_shap=("shap_value", "std"),
            n_rows=("shap_value", "size"),
            grey_fraction=("is_grey_point", "mean"),
        )
        .sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    )
    top_val = float(imp["mean_abs_shap"].iloc[0]) if len(imp) > 0 else 1.0
    imp["relative_importance_pct"] = 100.0 * imp["mean_abs_shap"] / max(top_val, 1e-12)
    imp["rank"] = np.arange(1, len(imp) + 1)

    top_feats = imp["source_feature"].head(15).tolist()
    feat_to_y = {f: len(top_feats) - 1 - i for i, f in enumerate(top_feats)}
    plot_df = long_df[long_df["source_feature"].isin(top_feats)].copy()
    plot_df["y_center"] = plot_df["source_feature"].map(feat_to_y).astype(float)
    plot_df["y_jittered"] = plot_df["y_center"] + rng.uniform(-0.22, 0.22, size=len(plot_df))

    out_prefix = f"{task_name}_{family}"
    long_df.to_csv(SHAP_DIR / f"{out_prefix}_shap_all_long.csv", index=False)
    imp.to_csv(SHAP_DIR / f"{out_prefix}_shap_importance.csv", index=False)
    plot_df.to_csv(SHAP_DIR / f"{out_prefix}_shap_top15_all_points.csv", index=False)
    plot_df[plot_df["is_grey_point"] == 0].to_csv(SHAP_DIR / f"{out_prefix}_shap_top15_numeric_colored.csv", index=False)
    plot_df[plot_df["is_grey_point"] == 1].to_csv(SHAP_DIR / f"{out_prefix}_shap_top15_grey_categorical_missing.csv", index=False)

    max_rep = float(np.max(replay_diffs)) if replay_diffs else np.nan
    max_add = float(np.max(add_diffs)) if add_diffs else np.nan
    n_rep_fail = int(np.sum(np.asarray(replay_diffs) > 1e-6))
    n_add_fail = int(np.sum(np.asarray(add_diffs) > 1e-5))

    check = {
        "task": task_name,
        "family": family,
        "target_unit": target_unit,
        "n_rows_explained": n_explained,
        "n_source_features": int(len(imp)),
        "max_replay_abs_diff": max_rep,
        "n_replay_exceeding_1e6": n_rep_fail,
        "max_additivity_abs_diff": max_add,
        "n_additivity_exceeding_1e5": n_add_fail,
        "top5_features": imp[["source_feature", "mean_abs_shap", "relative_importance_pct", "feature_is_categorical"]].head(5).to_dict(orient="records"),
    }
    print(
        f"[SHAP] {out_prefix}: explained={n_explained}, max_replay_diff={max_rep:.2e} (fail>1e-6: {n_rep_fail}), "
        f"max_add_diff={max_add:.2e} | top3={[r['source_feature'] for r in check['top5_features'][:3]]}",
        flush=True,
    )
    return check


def build_chemical_insights(d209: pd.DataFrame, d97: pd.DataFrame) -> None:
    """Compute paper-balanced observed & predicted catalytic-strategy and protocol summaries."""
    t1b_oof = pd.read_csv(RELEASE_ROOT / "results/modeling/task1b_209_rep1_oof_predictions.csv")
    et_1b = t1b_oof[t1b_oof["family"] == "ExtraTrees"].merge(
        d209[["record_id", "strategy_family", "protocol_family", "sacrificial_agent_family",
              "has_cobpy_cocatalyst", "gas_phase_or_vapor_flag", "has_heterojunction_design",
              "has_dopant_design", "has_sulfur_vacancy_design", "is_physical_mixture",
              "bet_m2_g", "bandgap_ev", "zis_electronegativity_mismatch", "loading_fraction_clean"]],
        on="record_id", how="left",
    )
    multi = et_1b.groupby("paper_group")["actual_log1p"].transform("size") >= 2
    et_m = et_1b[multi].copy()
    et_m["obs_centered_log1p"] = et_m["actual_log1p"] - et_m.groupby("paper_group")["actual_log1p"].transform("mean")

    et_m["strategy_label"] = et_m["strategy_family"].fillna("unreported")
    et_m.loc[et_m["is_pristine"] == 1.0, "strategy_label"] = "pristine_host_control"
    strat_paper = (
        et_m.groupby(["strategy_label", "paper_group"], as_index=False)
        .agg(obs_cen=("obs_centered_log1p", "mean"), pred_cen=("pred_centered_score", "mean"), obs_rate=("actual_rate", "mean"), n=("record_id", "size"))
    )
    strat_summary = (
        strat_paper.groupby("strategy_label", as_index=False)
        .agg(
            records=("n", "sum"),
            papers=("paper_group", "nunique"),
            paper_balanced_obs_centered_log1p=("obs_cen", "mean"),
            paper_balanced_pred_centered_score=("pred_cen", "mean"),
            median_obs_rate_umol_gcat_h=("obs_rate", "median"),
        )
        .sort_values("paper_balanced_obs_centered_log1p", ascending=False)
    )
    strat_summary.to_csv(SHAP_DIR / "chemical_insights_strategy_209.csv", index=False)

    d209_p = d209.copy()
    d209_p["protocol_family"] = d209_p["protocol_family"].fillna("unreported")
    proto_paper = (
        d209_p.groupby(["protocol_family", "paper_group"], as_index=False)
        .agg(med_rate=("co_rate_umol_gcat_h", "median"), mean_log1p=("log1p_co_rate", "mean"), n=("record_id", "size"))
    )
    proto_summary = (
        proto_paper.groupby("protocol_family", as_index=False)
        .agg(
            records=("n", "sum"),
            papers=("paper_group", "nunique"),
            paper_balanced_mean_log1p=("mean_log1p", "mean"),
            median_of_paper_median_rate=("med_rate", "median"),
        )
        .sort_values("paper_balanced_mean_log1p", ascending=False)
    )
    proto_summary.to_csv(SHAP_DIR / "chemical_insights_protocol_209.csv", index=False)

    t2a_oof = pd.read_csv(RELEASE_ROOT / "results/modeling/task2a_97_rep1_oof_predictions.csv")
    for fam in ("SVR", "ExtraTrees"):
        sub = t2a_oof[t2a_oof["family"] == fam].copy()
        sub["strategy_family"] = sub["strategy_family"].fillna("unreported")
        sp = sub.groupby(["strategy_family", "group"], as_index=False).agg(
            obs_dy=("actual_dy", "mean"), pred_dy=("pred_dy", "mean"), n=("record_id", "size")
        )
        ss = sp.groupby("strategy_family", as_index=False).agg(
            records=("n", "sum"),
            papers=("group", "nunique"),
            paper_balanced_obs_dy=("obs_dy", "mean"),
            paper_balanced_pred_dy=("pred_dy", "mean"),
        ).sort_values("paper_balanced_obs_dy", ascending=False)
        ss.to_csv(SHAP_DIR / f"chemical_insights_strategy_97_{fam}.csv", index=False)

    print("\nStrategy insights (209-row multi-sample papers, within-study centered):")
    print(strat_summary.to_string(index=False))
    print("\nProtocol-regime insights (209-row / 57 DOIs):")
    print(proto_summary.to_string(index=False))


def run_all_shap() -> dict[str, Any]:
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    d97 = pd.read_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv")

    checks = []
    for fam in ("ExtraTrees", "RandomForest", "XGBoost", "SVR"):
        checks.append(explain_saved_folds(
            "task1b_209_centered_lpo", fam, MODELS_DIR / "task1b_centered_lpo",
            d209, "record_id", "within-study centered ln(1 + CO rate)",
        ))
    for fam in ("RandomForest", "ExtraTrees", "XGBoost"):
        checks.append(explain_saved_folds(
            "task1a_209_abs_lpo", fam, MODELS_DIR / "task1a_abs_lpo",
            d209, "record_id", "ln(1 + CO rate)",
        ))
    for fam in ("ExtraTrees", "RandomForest", "XGBoost", "SVR"):
        checks.append(explain_saved_folds(
            "task2a_97_within_paper", fam, MODELS_DIR / "task2a_within_paper",
            d97, "record_id", "control-relative delta_log1p",
        ))

    report = {"exact_replay_checks": checks}
    (SHAP_DIR / "shap_replay_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    build_chemical_insights(d209, d97)
    return report


if __name__ == "__main__":
    run_all_shap()
