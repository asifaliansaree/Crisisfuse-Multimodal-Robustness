#!/usr/bin/env bash
# Full reproduction, in order. Every step can also be run alone.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-.venv/bin/python}
mkdir -p results/{figures,tables,metrics}
$PY scripts/download_data.py
$PY scripts/audit_dataset.py
$PY scripts/extract_embeddings.py
$PY scripts/run_experiments.py
for part in cv loeo or_target nonlinear; do $PY scripts/run_extensions.py "$part"; done
$PY scripts/error_analysis.py
$PY scripts/benchmark_cost.py
$PY scripts/benchmark_missing.py
$PY scripts/make_figures.py
$PY scripts/make_report.py
$PY scripts/build_notebooks.py
$PY scripts/build_slides.py
$PY scripts/build_report_pdf.py || echo 'PDF report skipped: Google Chrome not found'
$PY -m pytest -q
