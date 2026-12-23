"""Second-order TreeSHAP interaction decomposition and catalytic regime stratification.

Quantifies material-material versus material-protocol interaction shares across the
209-record cohort, chemical partner-class and sulfur-vacancy hierarchies, photoreactor
regime coupling, and sparse valence-band potential trends.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from explain_shap import get_pipeline_feature_names, map_transformed_to_source

RELEASE_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = RELEASE_ROOT / "data" / "curated"
RESULTS_DIR = RELEASE_ROOT / "results"
OUT_DIR = RESULTS_DIR / "catalytic_mechanisms"
ORIGIN_MAIN_DIR = RELEASE_ROOT / "origin_csv" / "Main_Figures"

PROTOCOL_FEATURES = {
    "protocol_family",
    "medium_family",
    "sacrificial_agent_family",
    "temperature_c",
    "liquid_volume_ml",
    "reaction_duration_h",
    "catalyst_mass_mg",
    "catalyst_concentration_g_l",
    "lamp_power_w",
    "cutoff_nm",
    "cutoff_photon_energy_ev",
    "irradiance_mw_cm2",
    "gas_phase_or_vapor_flag",
    "visible_light_flag",
    "full_or_solar_spectrum_flag",
    "has_cobpy_cocatalyst",
    "alcohol_coupled_flag",
}


def classify_partner_class(row: pd.Series) -> str:
    st = str(row.get("strategy_family", "")).lower()
    mf = str(row.get("modifier_family", "")).lower()
    mv = str(row.get("modifier_formula_verified", "")).lower()
    sl = str(row.get("sample_label", "")).lower()
    if row.get("is_pristine_or_host_control") == 1 or "host_or_morphology" in st or "pristine" in st:
        return "Pristine ZIS host"
    if row.get("is_physical_mixture") == 1 or "physical_mixture" in st:
        return "Physical mixture"
    blob = f"{mf} {mv} {sl}"
    if row.get("has_dopant_design") == 1 and row.get("has_heterojunction_design") != 1:
        return "Elemental dopant / vacancy-only"
    if any(
        k in blob
        for k in (
            "cds", "mos2", "mose2", "ws2", "cu2s", "cuxs", "cus", "nis", "cos",
            "ins", "cdin2s4", "znse", "ag2s", "bi2s3", "sns2", "fe3s4",
            "zn3in2s6", "sulfide", "zns",
        )
    ):
        return "Metal sulfide / chalcogenide partner"
    if any(
        k in blob
        for k in (
            "tio2", "in2o3", "bivo4", "bi2moo6", "cufe2o4", "ta2o5", "in_oh_3",
            "in(oh)3", "cuo", "cuxo", "nio", "wo3", "zno", "ceo2", "sno2",
            "bi2wo6", "biobr", "bi2o3", "fe2o3", "mno2", "co3o4", "v2o5",
            "nb2o5", "ga2o3", "srtio3", "oxide", "oh)3",
        )
    ):
        return "Metal oxide / hydroxide / oxometalate partner"
    if any(
        k in blob
        for k in (
            "cof", "mof", "uio", "c3n4", "cn", "carbon", "graphene", "rgo",
            "mxene", "ti3c2", "cnt", "c_dot", "pda", "zif", "mil-", "pcn-",
        )
    ):
        return "Carbon / g-C3N4 / COF / MOF / MXene partner"
    if any(k in blob for k in ("au", "ag", "pt", "pd", "cu", "ni", "co", "ru", "fe", "bi", "rh", "ir")):
        return "Metal / alloy / single-atom cocatalyst"
    if row.get("has_sulfur_vacancy_design") == 1:
        return "Elemental dopant / vacancy-only"
    return "Other / unspecified"


def run_catalytic_mechanisms() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ORIGIN_MAIN_DIR.mkdir(parents=True, exist_ok=True)

    d209 = pd.read_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv")
    d97 = pd.read_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv")

    y_log = d209["log1p_co_rate"].astype(float)
    d209["y_cen"] = y_log - y_log.groupby(d209["paper_group"]).transform("mean")

    m_dir = RESULTS_DIR / "saved_models" / "task1b_centered_lpo"
    pair_abs_sum: dict[tuple[str, str], float] = {}
    total_rows = 0
    max_sum_err = 0.0

    for fold in range(1, 6):
        bundle = joblib.load(m_dir / f"ExtraTrees_fold{fold}.joblib")
        pipe = bundle["pipeline"]
        feats = bundle["features"]
        num_cols = bundle["num_cols"]
        cat_cols = bundle["cat_cols"]
        te_df = d209.iloc[bundle["test_idx"]].reset_index(drop=True)

        X_te = pipe.named_steps["pre"].transform(te_df[feats])
        if hasattr(X_te, "toarray"):
            X_te = X_te.toarray()
        X_te = np.asarray(X_te, dtype=float)

        t_names = get_pipeline_feature_names(pipe)
        src_map = map_transformed_to_source(t_names, num_cols, cat_cols)

        expl = shap.TreeExplainer(pipe.named_steps["est"])
        inter = expl.shap_interaction_values(X_te)
        sv = expl.shap_values(X_te)
        max_sum_err = max(max_sum_err, float(np.max(np.abs(inter.sum(axis=2) - sv))))

        uniq_src = sorted(set(src_map))
        grp_cols = {s: [j for j, sm in enumerate(src_map) if sm == s] for s in uniq_src}
        total_rows += X_te.shape[0]

        for i_a, sa in enumerate(uniq_src):
            ca = grp_cols[sa]
            for sa_b in uniq_src[i_a + 1 :]:
                cb = grp_cols[sa_b]
                iv = 2.0 * inter[:, ca, :][:, :, cb].sum(axis=(1, 2))
                key = (sa, sa_b)
                pair_abs_sum[key] = pair_abs_sum.get(key, 0.0) + float(np.abs(iv).sum())

    pair_rows = []
    tot_mm = tot_mp = tot_pp = 0.0
    for (a, b), tot_abs in sorted(pair_abs_sum.items(), key=lambda kv: kv[1], reverse=True):
        a_p = a in PROTOCOL_FEATURES
        b_p = b in PROTOCOL_FEATURES
        if a_p and b_p:
            cat = "Protocol x Protocol"
            tot_pp += tot_abs
        elif a_p ^ b_p:
            cat = "Material x Protocol"
            tot_mp += tot_abs
        else:
            cat = "Material x Material"
            tot_mm += tot_abs
        pair_rows.append(
            {
                "feature_a": a,
                "feature_b": b,
                "interaction_category": cat,
                "mean_abs_2phi_ij": tot_abs / total_rows,
                "involves_pristine_flag": int("pristine" in a or "pristine" in b),
            }
        )
    tot_all = tot_mm + tot_mp + tot_pp
    pct_mm = 100.0 * tot_mm / tot_all
    pct_mp = 100.0 * tot_mp / tot_all
    pct_pp = 100.0 * tot_pp / tot_all

    inter_df = pd.DataFrame(pair_rows)
    inter_df.to_csv(OUT_DIR / "shap_interactions_task1b_209.csv", index=False)

    d209["partner_class"] = d209.apply(classify_partner_class, axis=1)
    partner_rows = []
    partner_summary = {}
    for cls_name, g in d209.groupby("partner_class"):
        pb = g.groupby("paper_group")["y_cen"].mean()
        rec = {
            "partner_class": cls_name,
            "n_records": int(len(g)),
            "n_papers": int(len(pb)),
            "paper_balanced_y_cen": float(pb.mean()),
            "raw_mean_y_cen": float(g["y_cen"].mean()),
            "median_bandgap_ev": float(g["bandgap_ev"].median()) if g["bandgap_ev"].notna().any() else None,
            "median_bet_m2_g": float(g["bet_m2_g"].median()) if g["bet_m2_g"].notna().any() else None,
            "median_delta_chi": (
                float(g["zis_electronegativity_mismatch"].median())
                if g["zis_electronegativity_mismatch"].notna().any()
                else None
            ),
        }
        partner_rows.append(rec)
        partner_summary[cls_name] = rec
    partner_df = pd.DataFrame(partner_rows).sort_values("paper_balanced_y_cen", ascending=False)
    partner_df.to_csv(OUT_DIR / "partner_class_hierarchy_209.csv", index=False)

    mod = d209[d209["is_pristine_or_host_control"].fillna(0) == 0].copy()
    sv_yes = mod[mod["has_sulfur_vacancy_design"] == 1]
    sv_no = mod[mod["has_sulfur_vacancy_design"] == 0]
    sv_summary = {
        "with_sulfur_vacancy": {
            "n_records": int(len(sv_yes)),
            "n_papers": int(sv_yes["paper_group"].nunique()),
            "paper_balanced_y_cen": float(sv_yes.groupby("paper_group")["y_cen"].mean().mean()),
        },
        "without_sulfur_vacancy": {
            "n_records": int(len(sv_no)),
            "n_papers": int(sv_no["paper_group"].nunique()),
            "paper_balanced_y_cen": float(sv_no.groupby("paper_group")["y_cen"].mean().mean()),
        },
    }

    d209["regime_coarse"] = np.where(
        d209["has_cobpy_cocatalyst"].fillna(0) == 1,
        "MeCN/TEOA + [Co(bpy)3]2+",
        np.where(
            d209["gas_phase_or_vapor_flag"].fillna(0) == 1,
            "Donor-free gas-solid H2O vapor",
            "Mediator-free liquid / slurry",
        ),
    )
    regime_rows = []
    regime_gaps = {}
    for reg, gr in d209.groupby("regime_coarse"):
        strat_means = {}
        for st, gs in gr.groupby("strategy_family", dropna=False):
            pb = gs.groupby("paper_group")["y_cen"].mean()
            rec = {
                "reactor_regime": reg,
                "strategy_family": str(st),
                "n_records": int(len(gs)),
                "n_papers": int(len(pb)),
                "paper_balanced_y_cen": float(pb.mean()),
                "raw_mean_y_cen": float(gs["y_cen"].mean()),
                "regime_median_co_rate": float(gr["co_rate_umol_gcat_h"].median()),
            }
            regime_rows.append(rec)
            strat_means[str(st)] = float(pb.mean())
        hj_val = strat_means.get("heterojunction_or_composite")
        pr_val = strat_means.get("host_or_morphology_control")
        if hj_val is not None and pr_val is not None:
            regime_gaps[reg] = {
                "heterojunction_y_cen": hj_val,
                "pristine_y_cen": pr_val,
                "hj_minus_pristine_gap": float(hj_val - pr_val),
                "n_records_regime": int(len(gr)),
                "n_papers_regime": int(gr["paper_group"].nunique()),
            }
    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(OUT_DIR / "regime_strategy_coupling_209.csv", index=False)

    d94 = d97[d97["control_is_zero"] == 0].copy()
    sub_vb = d94[["vb_vs_nhe_ev", "delta_log1p", "group"]].dropna()
    vb_rho, vb_p = spearmanr(sub_vb["vb_vs_nhe_ev"], sub_vb["delta_log1p"])
    evb_summary = {
        "n_records": int(len(sub_vb)),
        "n_papers": int(sub_vb["group"].nunique()),
        "spearman_rho": float(vb_rho),
        "p_value": float(vb_p),
    }

    fig09_rows = []
    for _, r in inter_df[inter_df["involves_pristine_flag"] == 0].head(11).iterrows():
        fig09_rows.append(
            {
                "panel": "Fig09a_2ndOrder_SHAP",
                "label": f"{r['feature_a']} x {r['feature_b']}",
                "group": r["interaction_category"],
                "value": float(r["mean_abs_2phi_ij"]),
                "n_records": int(total_rows),
                "n_papers": int(d209["paper_group"].nunique()),
            }
        )
    for _, r in partner_df.iterrows():
        fig09_rows.append(
            {
                "panel": "Fig09b_Partner_Class",
                "label": r["partner_class"],
                "group": "PartnerClass",
                "value": float(r["paper_balanced_y_cen"]),
                "n_records": int(r["n_records"]),
                "n_papers": int(r["n_papers"]),
            }
        )
    fig09_rows.append(
        {
            "panel": "Fig09b_Partner_Class",
            "label": "Sulfur-vacancy modified",
            "group": "SulfurVacancy",
            "value": sv_summary["with_sulfur_vacancy"]["paper_balanced_y_cen"],
            "n_records": sv_summary["with_sulfur_vacancy"]["n_records"],
            "n_papers": sv_summary["with_sulfur_vacancy"]["n_papers"],
        }
    )
    for reg, gvals in regime_gaps.items():
        fig09_rows.append(
            {
                "panel": "Fig09c_Regime_Coupling",
                "label": reg,
                "group": "Intimate heterojunction",
                "value": gvals["heterojunction_y_cen"],
                "n_records": gvals["n_records_regime"],
                "n_papers": gvals["n_papers_regime"],
            }
        )
        fig09_rows.append(
            {
                "panel": "Fig09c_Regime_Coupling",
                "label": reg,
                "group": "Pristine ZIS host",
                "value": gvals["pristine_y_cen"],
                "n_records": gvals["n_records_regime"],
                "n_papers": gvals["n_papers_regime"],
            }
        )
    pd.DataFrame(fig09_rows).to_csv(ORIGIN_MAIN_DIR / "Fig09_Catalytic_Mechanisms_Summary.csv", index=False)

    summary = {
        "n_rows_evaluated": int(total_rows),
        "second_order_shap": {
            "sum_identity_max_err": float(max_sum_err),
            "pct_material_x_material": float(pct_mm),
            "pct_material_x_protocol": float(pct_mp),
            "pct_protocol_x_protocol": float(pct_pp),
            "top_non_pristine_pairs": inter_df[inter_df["involves_pristine_flag"] == 0]
            .head(12)
            .to_dict(orient="records"),
        },
        "partner_class_hierarchy": partner_summary,
        "sulfur_vacancy_modified": sv_summary,
        "regime_strategy_gaps": regime_gaps,
        "evb_oxidation_subset": evb_summary,
    }
    (OUT_DIR / "catalytic_mechanisms_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Exact 2nd-order SHAP (n={total_rows}, err={max_sum_err:.2e}): "
        f"M×M={pct_mm:.1f}%, M×P={pct_mp:.1f}%, P×P={pct_pp:.1f}%"
    )
    print(f"Saved catalytic mechanism outputs to {OUT_DIR}")
    return summary


if __name__ == "__main__":
    run_catalytic_mechanisms()
