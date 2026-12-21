# For use inside the dlm-tvm development workspace (this directory is <workspace>/eval).
# Outputs go to <workspace>/results/dlmeval; the workspace's existing artifacts, tuning records and
# results are read, never written. Source after `scripts/01_setup.sh <preset> --reuse-env ../.run/env.sh`.
_here="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")" && pwd)"
. "$_here/env.local.sh"
export DLMEVAL_OUT="$_here/../results/dlmeval"
export DLMEVAL_ARTIFACTS="$_here/../artifacts"
export DLMEVAL_TUNE="$_here/../results/tune"
export DLMEVAL_HISTORY="$_here/../results"

export DLMEVAL_TUNE_READONLY=1
unset _here
