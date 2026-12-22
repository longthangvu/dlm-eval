#!/usr/bin/env bash
# The final evaluation's runs for one preset (configs/runs.toml). See docs/07_full_runs.md.
#
#   scripts/07_full.sh <preset> --dry-run [--verbose]   # every item: its steps, done or left, and the existing runs
#                                                       # it pairs with (any preset, from any machine)
#   scripts/07_full.sh <preset> [--item ID ...]         # run (on the preset's machine), in budget order
#
# Resumable: a finished step is skipped, so rerun the same command after an interruption. Items that need a later
# phase are held; conditional items (`when`) run only when named with --item.
set -euo pipefail
. "$(dirname "$0")/_env.sh"
[ $# -ge 1 ] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
exec python -m dlmeval.full "$@"
