#!/usr/bin/env bash
# history/e34/hostcount.sh <current|round1|round0> [model ...]
#
# dlmeval.profile.hostcount (CUDA) on B4 of this machine's preset and on its base row (B4's build at
# d = 0 through our loop: guesses=0, guesses_impl=ours), with the decoding loop at <round>
# (copy.sh makes the patched copy; `current` runs this repository). Default: all three models.
# Writes <DLMEVAL_OUT>/hostcount/<preset>/<model>/{B4,B4_base}@<round>.json; an existing file stops it.
set -euo pipefail
round=${1:?usage: history/e34/hostcount.sh <current|round1|round0> [model ...]}
shift
models=("$@")
[ ${#models[@]} -gt 0 ] || models=(sdar nemotron_diffusion fast_dllm_v2)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
case $round in
  current) src=$repo ;;
  round1|round0) src=$("$here/copy.sh" "$round") ;;
  *) echo "hostcount.sh: current, round1 or round0, not '$round'" >&2; exit 2 ;;
esac
: "${DLMEVAL_OUT:?source env.local.sh first}"
cd "$src"  # python -m imports the dlmeval of the working directory first
preset=$(python -c 'from dlmeval import presets; print(presets.current())')
for m in "${models[@]}"; do
  # B4 resolved for this preset: "<artifact dir>\t<runner args, comma-separated>"
  IFS=$'\t' read -r art args < <(python -m dlmeval.configs "$m" B4 --preset "$preset" | python -c '
import json, sys
from dlmeval import paths
c = json.load(sys.stdin)
print(paths.artifact(c["build"]["artifact"]), c["args"], sep="\t")')
  argv=()
  IFS=, read -ra kv <<< "$args"
  for a in "${kv[@]}"; do argv+=(--arg "$a"); done
  out="$DLMEVAL_OUT/hostcount/$preset/$m"
  python -m dlmeval.profile.hostcount "$m" --artifact "$art" "${argv[@]}" --out "$out/B4@$round.json"
  python -m dlmeval.profile.hostcount "$m" --artifact "$art" "${argv[@]}" --arg guesses=0 --arg guesses_impl=ours \
    --out "$out/B4_base@$round.json"
done
