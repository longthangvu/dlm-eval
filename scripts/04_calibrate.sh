#!/usr/bin/env bash
# Configuration selection. See docs/04_configuration.md.
#
#   scripts/04_calibrate.sh check                                   # the freeze: input hashes and the 45 choices
#   scripts/04_calibrate.sh select <model> [--mode cost|argmax_g|gpu_only|host_width|fixed:tir]
#                                                                   # the frozen selector's choice on this preset
#   scripts/04_calibrate.sh grid <model> <calib|heldout> [--dry-run]   # the measured grid (oracle and regret)
#
# check and select run on any machine (CPU; data/selector/ holds the frozen inputs). grid runs every cell of this
# preset's grid (configs/<model>.toml [grid]) on the calibration tasks (gsm8k, humaneval) or the held-out tasks
# (math500, mbpp, mbpp_plus, ifeval), the first 50 documents, through dlmeval.run.suite: each cell's manifests hold
# its timings, which the configuration cost reads. A finished cell is skipped.
# Profiling a new machine for the selector (the calibration workflow) is described step by step in
# docs/04_configuration.md; each of its steps runs under `python -m dlmeval.stages <stage>`.
set -euo pipefail
. "$(dirname "$0")/_env.sh"
cmd=${1:-}; shift || true
case $cmd in
  check)
    exec python -m dlmeval.select.freeze "$@" ;;
  select)
    model=${1:?model}; shift
    preset=$(python -c 'from dlmeval import presets; print(presets.current())')
    exec python -m dlmeval.select.configure "$model" --host "$preset" --print "$@" ;;
  grid)
    model=${1:?model}; split=${2:?calib or heldout}; shift 2
    case $split in
      calib) tasks=gsm8k,humaneval ;;
      heldout) tasks=math500,mbpp,mbpp_plus,ifeval ;;
      *) echo "grid: calib or heldout, not '$split'" >&2; exit 2 ;;
    esac
    rc=0
    for cell in $(python -m dlmeval.configs "$model" | awk '$1 ~ /^grid_/ {print $1}'); do
      python -m dlmeval.steps suite "$model" "$cell" --tasks "$tasks" --n 50 "$@" || rc=1
    done
    exit $rc ;;
  *)
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
