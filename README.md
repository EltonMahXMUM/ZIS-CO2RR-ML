# ZnIn2S4 Photocatalytic CO2-to-CO Machine-Learning Benchmark

Code, curated literature cohorts, audit records, figure-ready CSV tables, vector SVG figures, and automated tests accompanying:

> Mah, E. S.-Z.; Ong, W.-J. *Machine Learning with Literature-Derived Descriptors for Unseen-Paper Ranking and Control-Relative Prediction of CO Production via CO2 Photoreduction over ZnIn2S4 Photocatalysts* (Submitted to *Chemical Engineering Journal*, 2026).

## Contents

- `data/curated/`: Unit-verified parent corpus (`277` records, `75` papers), scope-verified ZnIn2S4 cohort (`209` records, `57` DOI groups), and matched-control cohort (`97` modified formulations, `18` papers; `94` nonzero-control subset).
- `data/audit/`: Feature dictionary, field-correction ledger (`221` entries), host-scope ledger, cohort reconciliation table, elemental reference constants, and data-hygiene log.
- `src/`: Modular Python 3.12 pipeline covering unsupervised literature-space diagnostics (`diagnostics.py`), nested cross-validation across eight regression families (`modeling.py`), held-out SHAP attribution on saved outer-fold pipelines (`explain_shap.py`), figure-ready CSV exports (`export_figure_csv.py`), modified-only and applicability-domain checks (`advanced_diagnostics.py`), second-order TreeSHAP interaction and regime coupling analyses (`catalytic_interactions.py`), physics-informed 5x5 leave-paper-out ranking and control-coupled Task 2b modeling (`physics_enhanced_lpo.py`), and the end-to-end entry point (`run_all.py`).
- `results/`: Pre-computed benchmark tables, held-out predictions, SHAP replay verification summaries, catalytic mechanism summaries, and serialized outer-fold models.
- `figure_csv/`: Copy-paste-ready CSV tables indexed by figure panel (`00_START_HERE_Figure_file_index.csv`).
- `figures_svg/`: Publication-ready vector SVG figures (`Figs. 1-10` and `Figs. S1-S4`).
- `tests/test_pipeline_integrity.py`: Nine automated `pytest` checks covering banned-column exclusion, zero-vs-missing separation, leave-paper-out group isolation, SHAP prediction replay (`< 1e-6`) and additivity (`< 1e-4`), grey-safe categorical separation, permutation significance, second-order SHAP identity, and physics-informed LPO metrics.

Original publisher PDFs are omitted for copyright compliance; DOI and provenance records remain in `data/audit/`.

## Environment Setup and Reproduction

Tested with Python 3.12:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python src/run_all.py
pytest -v
```

## License

Released under the MIT License (`LICENSE`).
