"""Dataset assembly and descriptor validation for ZnIn2S4 photocatalytic CO2-to-CO reduction.

Builds three linked cohorts:
  1. Eligible mass-normalized parent corpus (277 records, 75 papers).
  2. Scope-verified ZnIn2S4 cohort (209 records, 57 DOI groups).
  3. Matched-control modified cohort (97 formulations, 18 papers; 94 nonzero-control subset).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RELEASE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = RELEASE_ROOT / "data"
CURATED_DIR = DATA_DIR / "curated"
AUDIT_DIR = DATA_DIR / "audit"

DEFAULT_SOURCES = {
    "el277": CURATED_DIR / "cohort_277_eligible_mass_rate.csv",
    "obs209": CURATED_DIR / "cohort_209_scope_supported_clean.csv",
    "pairs97": CURATED_DIR / "cohort_97_matched_control_clean.csv",
    "field_corrections": AUDIT_DIR / "field_corrections_221.csv",
    "host_scope_ledger": AUDIT_DIR / "host_scope_ledger.csv",
    "cohort_flow": AUDIT_DIR / "cohort_flow_209.csv",
    "element_props": AUDIT_DIR / "element_properties.json",
}

BANNED_COLUMNS = {
    "modifier_d_orbital_interface_index",
    "vacancy_interface_synergy",
    "dual_redox_protocol_index",
    "candidate_series_scaled",
    "candidate_series_scaled_sq",
    "candidate_series_distance_to_mid",
    "candidate_series_rank",
}

T1_PHYS_NUM = [
    "bandgap_ev",
    "bet_m2_g",
    "nanosheet_thickness_nm",
    "pore_size_nm",
    "pore_volume_cm3_g",
]
T1_COMP_NUM = [
    "is_pristine_or_host_control",
    "has_modifier",
    "modifier_component_count",
    "has_sulfur_vacancy_design",
    "has_dopant_design",
    "has_heterojunction_design",
    "is_physical_mixture",
    "zis_electronegativity_mismatch",
    "zis_covalent_radius_mismatch",
    "modifier_magpie_mean_number",
    "modifier_magpie_avg_dev_number",
    "modifier_magpie_mean_atomicweight",
    "modifier_magpie_mean_covalentradius",
    "modifier_magpie_mean_electronegativity",
    "modifier_magpie_mean_nvalence",
    "modifier_magpie_mean_nunfilled",
    "loading_fraction_clean",
    "loading_weighted_en_mismatch_clean",
]
T1_MAT_CAT = [
    "strategy_family",
    "morphology_family",
    "modifier_family",
]
T1_PROTO_NUM = [
    "catalyst_mass_mg",
    "liquid_volume_ml",
    "temperature_c",
    "reaction_duration_h",
    "lamp_power_w",
    "cutoff_nm",
    "irradiance_mw_cm2",
    "catalyst_concentration_g_l",
    "cutoff_photon_energy_ev",
    "gas_phase_or_vapor_flag",
    "visible_light_flag",
    "full_or_solar_spectrum_flag",
    "has_cobpy_cocatalyst",
    "alcohol_coupled_flag",
]
T1_PROTO_CAT = [
    "protocol_family",
    "medium_family",
    "sacrificial_agent_family",
]

T2_CHAR_NUM = [
    "bandgap_ev",
    "bet_m2_g",
    "particle_size_nm",
    "nanosheet_thickness_nm",
    "pore_volume_cm3_g",
    "pore_size_nm",
    "co2_uptake_cm3_g",
    "delta_bandgap_ev",
    "delta_bet_m2_g",
]
T2_COMP_NUM = [
    "candidate_loading_fraction",
    "modifier_component_count",
    "has_sulfur_vacancy_design",
    "has_dopant_design",
    "has_heterojunction_design",
    "is_physical_mixture",
    "chem_mean_Z",
    "chem_mean_X",
    "chem_X_span",
    "modifier_magpie_mean_number",
    "modifier_magpie_avg_dev_number",
    "modifier_magpie_mean_atomicweight",
    "modifier_magpie_avg_dev_atomicweight",
    "modifier_magpie_mean_covalentradius",
    "modifier_magpie_avg_dev_covalentradius",
    "modifier_magpie_mean_electronegativity",
    "modifier_magpie_avg_dev_electronegativity",
    "modifier_magpie_mean_nvalence",
    "modifier_magpie_mean_nunfilled",
    "zis_electronegativity_mismatch",
    "zis_covalent_radius_mismatch",
    "loading_weighted_en_mismatch_clean",
]
T2_BROAD_CAT = ["strategy_family"]
T2_HIGHCARD_CAT = ["modifier_family", "morphology_family"]
T2_PROTO_NUM = [
    "catalyst_mass_mg",
    "liquid_volume_ml",
    "reaction_duration_h",
    "lamp_power_w",
    "cutoff_nm",
    "catalyst_concentration_g_l",
    "cutoff_photon_energy_ev",
    "gas_phase_or_vapor_flag",
    "visible_light_flag",
    "full_or_solar_spectrum_flag",
    "has_cobpy_cocatalyst",
    "alcohol_coupled_flag",
]
T2_PROTO_CAT = ["protocol_family", "medium_family", "sacrificial_agent_family"]
T2_SERIES_RAW_NUM = [
    "candidate_series_value",
    "candidate_series_log1p",
    "label_numeric_count",
    "label_is_physical_mixture",
    "label_has_molecular_cocatalyst",
    "label_has_vacancy_marker",
    "label_has_calcination_marker",
]
T2_SERIES_CAT = ["label_dose_basis", "candidate_series_basis"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_bool_float(series: pd.Series) -> pd.Series:
    def _conv(x: Any) -> float:
        if pd.isna(x):
            return np.nan
        s = str(x).strip().lower()
        if s in ("true", "1", "1.0", "yes"):
            return 1.0
        if s in ("false", "0", "0.0", "no"):
            return 0.0
        return np.nan
    return series.map(_conv).astype(float)


def _clean_cat(series: pd.Series) -> pd.Series:
    bad = {"", "nan", "null", "none", "unknown", "unreported", "not reported", "not_reported", "n/a", "na", "none reported"}
    return series.map(lambda x: np.nan if pd.isna(x) or str(x).strip().lower() in bad else str(x).strip())


def build_curated_datasets(sources: dict[str, Path] = DEFAULT_SOURCES) -> dict[str, Any]:
    """Assemble audited, audited 209-row and 97-row datasets plus full audit logs."""
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    el277 = pd.read_csv(sources["el277"], low_memory=False)
    obs209 = pd.read_csv(sources["obs209"], low_memory=False)
    pairs97 = pd.read_csv(sources["pairs97"], low_memory=False)
    fc = pd.read_csv(sources["field_corrections"], low_memory=False)

    shutil.copy2(sources["field_corrections"], AUDIT_DIR / "field_corrections_221.csv")
    shutil.copy2(sources["host_scope_ledger"], AUDIT_DIR / "host_scope_ledger.csv")
    shutil.copy2(sources["cohort_flow"], AUDIT_DIR / "cohort_flow_209.csv")
    shutil.copy2(sources["element_props"], AUDIT_DIR / "element_properties.json")

    audit: dict[str, Any] = {
        "source_hashes": {k: sha256_file(p) for k, p in sources.items()},
        "banned_columns_removed": sorted(BANNED_COLUMNS),
        "fixes": {},
    }

    keep_277 = [c for c in el277.columns if not c.startswith("emb_") and c not in BANNED_COLUMNS]
    el277_public = el277[keep_277].copy()
    el277_public.to_csv(CURATED_DIR / "cohort_277_eligible_mass_rate.csv", index=False)

    join_from_277 = [
        "is_pristine_or_host_control", "has_modifier", "modifier_component_count",
        "has_sulfur_vacancy_design", "has_dopant_design", "has_heterojunction_design", "is_physical_mixture",
        "strategy_family", "morphology_family",
        "zis_electronegativity_mismatch", "zis_covalent_radius_mismatch",
        "modifier_magpie_mean_number", "modifier_magpie_avg_dev_number",
        "modifier_magpie_mean_atomicweight", "modifier_magpie_mean_covalentradius",
        "modifier_magpie_mean_electronegativity", "modifier_magpie_mean_nvalence", "modifier_magpie_mean_nunfilled",
        "protocol_family", "medium_family", "sacrificial_agent_family",
        "gas_phase_or_vapor_flag", "visible_light_flag", "full_or_solar_spectrum_flag",
        "has_cobpy_cocatalyst", "alcohol_coupled_flag",
        "loading_fraction_if_percent_or_ratio",
    ]
    join_from_277 = [c for c in join_from_277 if c in el277.columns and c not in obs209.columns]
    d209 = obs209.merge(
        el277[["master_record_id"] + join_from_277],
        left_on="record_id", right_on="master_record_id", how="left", validate="one_to_one",
    ).drop(columns=["master_record_id"])

    for bcol in [
        "is_pristine_or_host_control", "has_modifier", "has_sulfur_vacancy_design",
        "has_dopant_design", "has_heterojunction_design", "is_physical_mixture",
        "gas_phase_or_vapor_flag", "visible_light_flag", "full_or_solar_spectrum_flag",
        "has_cobpy_cocatalyst", "alcohol_coupled_flag",
    ]:
        if bcol in d209.columns:
            d209[bcol] = parse_bool_float(d209[bcol])

    d209["catalyst_mass_mg"] = pd.to_numeric(d209["catalyst_mass_mg"], errors="coerce")
    d209["liquid_volume_ml"] = pd.to_numeric(d209["liquid_volume_ml"], errors="coerce")
    d209["cutoff_nm"] = pd.to_numeric(d209["cutoff_nm"], errors="coerce")
    d209["catalyst_concentration_g_l"] = d209["catalyst_mass_mg"] / d209["liquid_volume_ml"].where(d209["liquid_volume_ml"] > 0)
    d209["cutoff_photon_energy_ev"] = 1239.841984 / d209["cutoff_nm"].where(d209["cutoff_nm"] > 0)

    is_prist_209 = d209["is_pristine_or_host_control"].eq(1.0)
    has_magpie_en_209 = pd.to_numeric(d209["modifier_magpie_mean_electronegativity"], errors="coerce").notna()
    has_magpie_cr_209 = pd.to_numeric(d209["modifier_magpie_mean_covalentradius"], errors="coerce").notna()

    en_mis_209 = pd.to_numeric(d209["zis_electronegativity_mismatch"], errors="coerce")
    cr_mis_209 = pd.to_numeric(d209["zis_covalent_radius_mismatch"], errors="coerce")
    n_en_zero_fix_209 = int(((~is_prist_209) & (~has_magpie_en_209) & en_mis_209.eq(0.0)).sum())
    n_cr_zero_fix_209 = int(((~is_prist_209) & (~has_magpie_cr_209) & cr_mis_209.eq(0.0)).sum())

    en_mis_209 = en_mis_209.where(has_magpie_en_209, np.nan)
    en_mis_209 = en_mis_209.where(~is_prist_209, 0.0)
    cr_mis_209 = cr_mis_209.where(has_magpie_cr_209, np.nan)
    cr_mis_209 = cr_mis_209.where(~is_prist_209, 0.0)
    d209["zis_electronegativity_mismatch"] = en_mis_209
    d209["zis_covalent_radius_mismatch"] = cr_mis_209

    load_209 = pd.to_numeric(d209["loading_fraction_if_percent_or_ratio"], errors="coerce")
    alauddin_ids = set(fc.loc[fc["field"] == "loading_fraction_if_percent_or_ratio", "record_id"])
    load_209 = load_209.where(~d209["record_id"].isin(alauddin_ids), np.nan)
    load_209 = load_209.where(~is_prist_209, 0.0)
    d209["loading_fraction_clean"] = load_209
    lw_en_209 = load_209 * en_mis_209
    lw_en_209 = lw_en_209.where(~is_prist_209, 0.0)
    d209["loading_weighted_en_mismatch_clean"] = lw_en_209

    for ccol in T1_MAT_CAT + T1_PROTO_CAT:
        d209[ccol] = _clean_cat(d209[ccol])

    sig_cols = [
        "paper_group", "medium_family", "sacrificial_agent_family",
        "gas_phase_or_vapor_flag", "visible_light_flag",
        "has_cobpy_cocatalyst", "alcohol_coupled_flag",
        "lamp_power_w", "cutoff_nm",
    ]
    d209["protocol_signature"] = d209[sig_cols].fillna("NA").astype(str).agg("|".join, axis=1)
    d209["log1p_co_rate"] = np.log1p(pd.to_numeric(d209["co_rate_umol_gcat_h"], errors="coerce"))

    d209 = d209[[c for c in d209.columns if c not in BANNED_COLUMNS]].copy()
    d209.to_csv(CURATED_DIR / "cohort_209_scope_supported_clean.csv", index=False)

    audit["fixes"]["cohort_209"] = {
        "rows": int(len(d209)),
        "doi_groups": int(d209["paper_group"].nunique()),
        "papers_n_ge_3": int((d209["paper_group"].value_counts() >= 3).sum()),
        "identical_protocol_series_n_ge_3": int((d209["protocol_signature"].value_counts() >= 3).sum()),
        "pristine_controls": int(is_prist_209.sum()),
        "zero_encoded_en_mismatch_fixed_to_nan": n_en_zero_fix_209,
        "zero_encoded_cr_mismatch_fixed_to_nan": n_cr_zero_fix_209,
    }

    d97 = pairs97.copy()
    fc_apply_fields = {
        "bandgap_ev", "bet_m2_g", "pore_size_nm", "pore_volume_cm3_g",
        "nanosheet_thickness_nm", "reaction_duration_h",
    }
    n_fc_applied = 0
    for _, row in fc[fc["record_id"].isin(d97["record_id"]) & fc["field"].isin(fc_apply_fields)].iterrows():
        rid, fld, new_val = row["record_id"], row["field"], row["new_value"]
        val = np.nan if pd.isna(new_val) or str(new_val).strip() == "" else float(new_val)
        d97.loc[d97["record_id"] == rid, fld] = val
        n_fc_applied += 1
    if "control_bandgap_ev" in d97.columns:
        d97.loc[d97["record_id"].isin(["HBR0001", "HBR0002", "HBR0003"]), "delta_bandgap_ev"] = (
            pd.to_numeric(d97.loc[d97["record_id"].isin(["HBR0001", "HBR0002", "HBR0003"]), "bandgap_ev"], errors="coerce")
            - pd.to_numeric(d97.loc[d97["record_id"].isin(["HBR0001", "HBR0002", "HBR0003"]), "control_bandgap_ev"], errors="coerce")
        )
    if "control_bet_m2_g" in d97.columns:
        d97.loc[d97["record_id"].isin(["HBR0001", "HBR0002", "HBR0003"]), "delta_bet_m2_g"] = (
            pd.to_numeric(d97.loc[d97["record_id"].isin(["HBR0001", "HBR0002", "HBR0003"]), "bet_m2_g"], errors="coerce")
            - pd.to_numeric(d97.loc[d97["record_id"].isin(["HBR0001", "HBR0002", "HBR0003"]), "control_bet_m2_g"], errors="coerce")
        )

    has_magpie_en_97 = pd.to_numeric(d97["modifier_magpie_mean_electronegativity"], errors="coerce").notna()
    has_magpie_cr_97 = pd.to_numeric(d97["modifier_magpie_mean_covalentradius"], errors="coerce").notna()
    n_en_zero_fix_97 = int(((~has_magpie_en_97) & pd.to_numeric(d97["zis_electronegativity_mismatch"], errors="coerce").eq(0.0)).sum())
    n_cr_zero_fix_97 = int(((~has_magpie_cr_97) & pd.to_numeric(d97["zis_covalent_radius_mismatch"], errors="coerce").eq(0.0)).sum())
    d97["zis_electronegativity_mismatch"] = pd.to_numeric(d97["zis_electronegativity_mismatch"], errors="coerce").where(has_magpie_en_97, np.nan)
    d97["zis_covalent_radius_mismatch"] = pd.to_numeric(d97["zis_covalent_radius_mismatch"], errors="coerce").where(has_magpie_cr_97, np.nan)

    load_97 = pd.to_numeric(d97["candidate_loading_fraction"], errors="coerce")
    n_lw_zero_fix_97 = int((load_97.isna() & pd.to_numeric(d97["loading_weighted_en_mismatch"], errors="coerce").eq(0.0)).sum())
    d97["loading_weighted_en_mismatch_clean"] = load_97 * d97["zis_electronegativity_mismatch"]

    d97["catalyst_mass_mg"] = pd.to_numeric(d97["catalyst_mass_mg"], errors="coerce")
    d97["liquid_volume_ml"] = pd.to_numeric(d97["liquid_volume_ml"], errors="coerce")
    d97["cutoff_nm"] = pd.to_numeric(d97["cutoff_nm"], errors="coerce")
    d97["catalyst_concentration_g_l"] = d97["catalyst_mass_mg"] / d97["liquid_volume_ml"].where(d97["liquid_volume_ml"] > 0)
    d97["cutoff_photon_energy_ev"] = 1239.841984 / d97["cutoff_nm"].where(d97["cutoff_nm"] > 0)

    d97["is_zero_control_cdin2s4"] = (
        d97["control_rate"].eq(0.0) | d97["modifier_family"].astype(str).str.lower().str.contains("cdin", na=False)
    ).astype(int)

    for ccol in T2_BROAD_CAT + T2_HIGHCARD_CAT + T2_PROTO_CAT + T2_SERIES_CAT:
        if ccol in d97.columns:
            d97[ccol] = _clean_cat(d97[ccol])

    drop_97 = set(BANNED_COLUMNS) | {"loading_weighted_en_mismatch"}
    keep_97 = [c for c in d97.columns if not c.startswith("emb_") and c not in drop_97]
    d97_clean = d97[keep_97].copy()
    d97_clean.to_csv(CURATED_DIR / "cohort_97_matched_control_clean.csv", index=False)

    audit["fixes"]["cohort_97"] = {
        "rows": int(len(d97_clean)),
        "papers": int(d97_clean["group"].nunique()),
        "zero_control_cdin2s4_rows": int(d97_clean["is_zero_control_cdin2s4"].sum()),
        "oct16_verified_field_corrections_applied": n_fc_applied,
        "zero_encoded_loading_en_mismatch_fixed_to_nan": n_lw_zero_fix_97,
        "zero_encoded_en_mismatch_fixed_to_nan": n_en_zero_fix_97,
        "zero_encoded_cr_mismatch_fixed_to_nan": n_cr_zero_fix_97,
    }

    meta_defs = {
        "bandgap_ev": ("Characterization", "eV", "Reported optical bandgap"),
        "bet_m2_g": ("Characterization", "m^2 g^-1", "Reported BET specific surface area"),
        "nanosheet_thickness_nm": ("Characterization", "nm", "Reported nanosheet thickness"),
        "pore_size_nm": ("Characterization", "nm", "Reported pore size"),
        "pore_volume_cm3_g": ("Characterization", "cm^3 g^-1", "Reported pore volume"),
        "particle_size_nm": ("Characterization", "nm", "Reported particle size"),
        "co2_uptake_cm3_g": ("Characterization", "cm^3 g^-1", "Reported CO2 adsorption capacity"),
        "delta_bandgap_ev": ("Control-relative char.", "eV", "Candidate minus matched-control optical bandgap"),
        "delta_bet_m2_g": ("Control-relative char.", "m^2 g^-1", "Candidate minus matched-control BET surface area"),
        "is_pristine_or_host_control": ("Composition/Design", "binary", "1 if unmodified pristine host control, 0 otherwise"),
        "has_modifier": ("Composition/Design", "binary", "1 if host carries a dopant, cocatalyst, or heterojunction partner"),
        "modifier_component_count": ("Composition/Design", "count", "Number of distinct modification components"),
        "has_sulfur_vacancy_design": ("Composition/Design", "binary", "Explicit sulfur-vacancy engineering indicator"),
        "has_dopant_design": ("Composition/Design", "binary", "Explicit elemental doping indicator"),
        "has_heterojunction_design": ("Composition/Design", "binary", "Explicit heterojunction/composite indicator"),
        "is_physical_mixture": ("Composition/Design", "binary", "Physical mixture control indicator"),
        "zis_electronegativity_mismatch": ("Composition/Design", "Pauling", "|mean X_modifier - mean X_ZnIn2S4|; 0 only for pristine host, NaN if modifier formula unavailable"),
        "zis_covalent_radius_mismatch": ("Composition/Design", "pm", "|mean r_cov,modifier - mean r_cov,ZnIn2S4|; 0 only for pristine host, NaN if unavailable"),
        "modifier_magpie_mean_number": ("Composition/Design", "dimensionless", "Stoichiometric mean atomic number of modifier"),
        "modifier_magpie_avg_dev_number": ("Composition/Design", "dimensionless", "Mean absolute deviation of modifier atomic number"),
        "modifier_magpie_mean_atomicweight": ("Composition/Design", "u", "Stoichiometric mean atomic weight of modifier"),
        "modifier_magpie_avg_dev_atomicweight": ("Composition/Design", "u", "Mean absolute deviation of modifier atomic weight"),
        "modifier_magpie_mean_covalentradius": ("Composition/Design", "pm", "Stoichiometric mean covalent radius of modifier"),
        "modifier_magpie_avg_dev_covalentradius": ("Composition/Design", "pm", "Mean absolute deviation of modifier covalent radius"),
        "modifier_magpie_mean_electronegativity": ("Composition/Design", "Pauling", "Stoichiometric mean Pauling electronegativity of modifier"),
        "modifier_magpie_avg_dev_electronegativity": ("Composition/Design", "Pauling", "Mean absolute deviation of modifier Pauling electronegativity"),
        "modifier_magpie_mean_nvalence": ("Composition/Design", "electrons", "Stoichiometric mean valence electron count of modifier"),
        "modifier_magpie_mean_nunfilled": ("Composition/Design", "electrons", "Stoichiometric mean unfilled valence orbitals of modifier"),
        "chem_mean_Z": ("Composition/Design", "dimensionless", "Whole-catalyst formula mean atomic number"),
        "chem_mean_X": ("Composition/Design", "Pauling", "Whole-catalyst formula mean Pauling electronegativity"),
        "chem_X_span": ("Composition/Design", "Pauling", "Whole-catalyst formula electronegativity span"),
        "loading_fraction_clean": ("Composition/Design", "fraction", "Explicit mass/molar percentage or ratio fraction; 0 only for pristine host, NaN when unreported"),
        "candidate_loading_fraction": ("Composition/Design", "fraction", "Explicit percentage or ratio loading fraction in matched cohort; NaN when unreported"),
        "loading_weighted_en_mismatch_clean": ("Composition/Design", "Pauling", "loading_fraction * zis_electronegativity_mismatch; NaN whenever loading or modifier formula is missing"),
        "strategy_family": ("Material Category", "nominal", "Broad modification strategy (heterojunction, dopant, vacancy-heterojunction, physical mixture, pristine)"),
        "morphology_family": ("Material Category", "nominal", "Reported nanostructure morphology class"),
        "modifier_family": ("Material Category", "nominal", "Encoded modifier/partner family"),
        "catalyst_mass_mg": ("Protocol/Condition", "mg", "Photocatalyst mass charged in reactor"),
        "liquid_volume_ml": ("Protocol/Condition", "mL", "Liquid reaction-medium volume"),
        "temperature_c": ("Protocol/Condition", "deg C", "Reported reaction temperature"),
        "reaction_duration_h": ("Protocol/Condition", "h", "Reported irradiation/measurement duration"),
        "lamp_power_w": ("Protocol/Condition", "W", "Nominal lamp electrical power"),
        "cutoff_nm": ("Protocol/Condition", "nm", "Optical long-pass cutoff filter wavelength"),
        "irradiance_mw_cm2": ("Protocol/Condition", "mW cm^-2", "Reported incident optical irradiance"),
        "catalyst_concentration_g_l": ("Protocol/Condition", "g L^-1", "catalyst_mass_mg / liquid_volume_ml"),
        "cutoff_photon_energy_ev": ("Protocol/Condition", "eV", "1239.841984 / cutoff_nm (cutoff photon-energy equivalent)"),
        "gas_phase_or_vapor_flag": ("Protocol/Condition", "binary", "1 for gas-solid / water-vapor operation, 0 for liquid suspension"),
        "visible_light_flag": ("Protocol/Condition", "binary", "1 if visible-light cutoff applied"),
        "full_or_solar_spectrum_flag": ("Protocol/Condition", "binary", "1 if full-spectrum Xe or simulated solar illumination"),
        "has_cobpy_cocatalyst": ("Protocol/Condition", "binary", "1 if homogeneous [Co(bpy)3]2+ molecular cocatalyst is present"),
        "alcohol_coupled_flag": ("Protocol/Condition", "binary", "1 if CO2 reduction is coupled to selective alcohol oxidation"),
        "dual_redox_protocol_index": ("Protocol/Condition", "ordinal", "Single-reaction (1) vs coupled dual-redox (2) protocol indicator"),
        "protocol_family": ("Protocol/Condition", "nominal", "Grouped photocatalytic reaction-protocol family"),
        "medium_family": ("Protocol/Condition", "nominal", "Grouped solvent / reaction-medium family"),
        "sacrificial_agent_family": ("Protocol/Condition", "nominal", "Grouped electron-donor / sacrificial-agent family"),
        "candidate_series_value": ("Series Metadata (Ablation Only)", "basis-specific", "Reported or label-parsed series coordinate"),
        "candidate_series_log1p": ("Series Metadata (Ablation Only)", "dimensionless", "ln(1 + max(candidate_series_value, 0))"),
        "candidate_series_basis": ("Series Metadata (Ablation Only)", "nominal", "Basis of series coordinate (percent, precursor_mass_g, ratio, suffix, etc.)"),
        "label_dose_basis": ("Series Metadata (Ablation Only)", "nominal", "Label-derived dose notation basis"),
        "label_numeric_count": ("Series Metadata (Ablation Only)", "count", "Heuristic numeric token count from sample label"),
        "label_is_physical_mixture": ("Series Metadata (Ablation Only)", "binary", "Label contains physical-mixture keyword"),
        "label_has_molecular_cocatalyst": ("Series Metadata (Ablation Only)", "binary", "Label contains Co(bpy) keyword"),
        "label_has_vacancy_marker": ("Series Metadata (Ablation Only)", "binary", "Label contains sulfur-vacancy keyword"),
        "label_has_calcination_marker": ("Series Metadata (Ablation Only)", "binary", "Label contains calcination/annealing keyword"),
    }

    dict_rows = []
    all_cols = list(dict.fromkeys(
        T1_PHYS_NUM + T1_COMP_NUM + T1_MAT_CAT + T1_PROTO_NUM + T1_PROTO_CAT
        + T2_CHAR_NUM + T2_COMP_NUM + T2_BROAD_CAT + T2_HIGHCARD_CAT
        + T2_PROTO_NUM + T2_PROTO_CAT + T2_SERIES_RAW_NUM + T2_SERIES_CAT
    ))
    for col in all_cols:
        grp, unit, desc = meta_defs.get(col, ("Other", "-", col))
        cov_209 = float(d209[col].notna().mean()) if col in d209.columns else np.nan
        n_209 = int(d209[col].notna().sum()) if col in d209.columns else 0
        vp_209 = int(sum(g[col].nunique(dropna=True) > 1 for _, g in d209.groupby("paper_group"))) if col in d209.columns else 0
        cov_97 = float(d97_clean[col].notna().mean()) if col in d97_clean.columns else np.nan
        n_97 = int(d97_clean[col].notna().sum()) if col in d97_clean.columns else 0
        vp_97 = int(sum(g[col].nunique(dropna=True) > 1 for _, g in d97_clean.groupby("group"))) if col in d97_clean.columns else 0
        dict_rows.append({
            "column": col,
            "feature_class": grp,
            "unit": unit,
            "definition": desc,
            "n_observed_209": n_209,
            "coverage_209": round(cov_209, 4) if pd.notna(cov_209) else np.nan,
            "varying_papers_209_of_57": vp_209,
            "n_observed_97": n_97,
            "coverage_97": round(cov_97, 4) if pd.notna(cov_97) else np.nan,
            "varying_papers_97_of_18": vp_97,
        })
    pd.DataFrame(dict_rows).to_csv(AUDIT_DIR / "feature_dictionary_clean.csv", index=False)

    (AUDIT_DIR / "data_hygiene_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit["fixes"], indent=2))
    return audit


if __name__ == "__main__":
    build_curated_datasets()
