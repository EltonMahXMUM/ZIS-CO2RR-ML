"""Run the full analysis pipeline from curated tables through modeling, SHAP, and exports."""
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from advanced_diagnostics import main as run_advanced_diagnostics
from catalytic_interactions import run_catalytic_mechanisms
from diagnostics import run_diagnostics
from explain_shap import run_all_shap
from export_figure_csv import export_all_origin_and_previews
from modeling import run_all_modeling
from physics_enhanced_lpo import run_all_physics_enhanced


def main() -> None:
    print("[1/7] Running correlation and literature-space diagnostics...", flush=True)
    run_diagnostics()
    print("[2/7] Running nested cross-validation benchmarks and ablations...", flush=True)
    run_all_modeling()
    print("[3/7] Computing held-out SHAP attributions and category summaries...", flush=True)
    run_all_shap()
    print("[4/7] Exporting figure-ready CSV tables and verification previews...", flush=True)
    export_all_origin_and_previews()
    print("[5/7] Running modified-only ranking, L1 LPO, design windows, and AD checks...", flush=True)
    run_advanced_diagnostics()
    print("[6/7] Computing second-order TreeSHAP interactions and regime coupling...", flush=True)
    run_catalytic_mechanisms()
    print("[7/7] Running physics-informed 5x5 LPO ranking and Task 2b suite...", flush=True)
    run_all_physics_enhanced()
    print("Pipeline completed.", flush=True)


if __name__ == "__main__":
    main()
