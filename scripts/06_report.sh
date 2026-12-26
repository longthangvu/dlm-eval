#!/usr/bin/env bash
# The reports, figures and tables from the runs that exist. See docs/06_analysis.md.
#
#   scripts/06_report.sh --all [--paper-dir ../paper] [--presets ws orin m4] [--dry-run]
#   scripts/06_report.sh --only latency,accuracy,selector,config_cost,completion,instrumentation,sweeps,deploy,saturation,ablation,remaining,principles
#
# Writes <DLMEVAL_OUT>/report/<UTC stamp>_all/ (one subdirectory per report, index.json with every command, and
# what was skipped for lack of inputs). --paper-dir also snapshots each report's JSON into <paper>/data/ (with
# PROVENANCE.tsv) and regenerates the paper's figures and macro files there.
set -euo pipefail
. "$(dirname "$0")/_env.sh"
args=()
for a in "$@"; do [ "$a" = --all ] || args+=("$a"); done
exec python -m dlmeval.report.all ${args[@]+"${args[@]}"}
