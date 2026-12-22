#!/usr/bin/env bash
# Smoke test of this machine's environment and builds. See docs/01_setup.md.
#
#   scripts/00_smoke.sh [--models m,...] [--configs B2,B4] [--n 3] [--tokens 128] [--compare <earlier smoke dir>]
#
# Prints the environment (torch, its device, TVM and where it comes from, the patch set), then decodes n - 1
# GSM8K requests (after one warm-up) per model on B2 and B4 of this machine's preset, and writes
# <DLMEVAL_OUT>/smoke/<preset>/<stamp>/smoke.json with each request's output sha1. --compare checks the sha1s
# against an earlier smoke run (a new TVM build against the existing one: identical outputs).
set -euo pipefail
. "$(dirname "$0")/_env.sh"
exec python -m dlmeval.smoke "$@"
