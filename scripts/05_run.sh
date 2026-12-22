#!/usr/bin/env bash
# One measurement on this machine. See docs/05_end_to_end.md (request runs) and docs/06_analysis.md (profiles).
#
#   scripts/05_run.sh suite <model> <config> --tasks gsm8k,humaneval|all [--n 50] [--args K=V,...] [--repeat K]
#   scripts/05_run.sh profile <model> <config> [--n 10] [--tokens 256] [--task gsm8k] [--context N] [--args A] [--as NAME]
#   scripts/05_run.sh sweep <model> <config> --axis context|budget --value V [--n 5]
#   scripts/05_run.sh cold <model>                         # B1's cold compile, empty Inductor cache
#   scripts/05_run.sh hostcount <model> [--round current|round1|round0]
#   scripts/05_run.sh log <model> --task <lm-eval task> [--n 50] [--tokens 2048]
#   scripts/05_run.sh kind_bench <model> <build> [--past 256,1024,2048,4096]
#   scripts/05_run.sh microbench [--models m,...]
# Add --dry-run to any of them: what it would run, and what is done. Everything writes under $DLMEVAL_OUT, and a
# finished step is skipped, so a rerun resumes (python -m dlmeval.steps --help has the details).
set -euo pipefail
. "$(dirname "$0")/_env.sh"
[ $# -ge 1 ] || { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
exec python -m dlmeval.steps "$@"
