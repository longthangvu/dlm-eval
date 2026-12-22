#!/usr/bin/env bash
# Export the builds of configs/<model>.toml for this machine's preset. See docs/03_builds.md.
#
#   scripts/03_build.sh <model> [<build> ...]          # the named builds (default: every build of the preset)
#   scripts/03_build.sh <model> <build> ... --dry-run  # what would be exported, and what exists
#   scripts/03_build.sh <model> <build> ... --retime   # export an existing build again, timed; record and remove it
#   scripts/03_build.sh <model> <build> ... --remove   # delete builds this repository made (never historical ones)
#
# Artifacts go to $DLMEVAL_ARTIFACTS/<artifact>/ (the artifact names are in configs/<model>.toml). An existing
# artifact is not exported again. Each export is timed by dlmeval.stages (stage `build`: wall seconds and peak RSS
# into <DLMEVAL_OUT>/stages/<preset>.jsonl). Tuning records go to $DLMEVAL_TUNE (read only in the development
# workspace: new selection rows go to <DLMEVAL_OUT>/tune/).
set -euo pipefail
. "$(dirname "$0")/_env.sh"
[ $# -ge 1 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
exec python -m dlmeval.steps build "$@"
