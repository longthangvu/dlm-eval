# Sourced by scripts/0*.sh: the repository root as the working directory, and the environment
# scripts/01_setup.sh wrote (env.local.sh), unless one is active already (env.local.sh or, in the development
# workspace, env.workspace.sh, which sources it).
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [ -z "${DLMEVAL_BACKEND:-}" ]; then
  [ -f "$root/env.local.sh" ] || { echo "no env.local.sh: run scripts/01_setup.sh first (docs/01_setup.md)" >&2; exit 2; }
  . "$root/env.local.sh"
fi
export HF_ALLOW_CODE_EVAL=1   # humaneval / mbpp scoring executes the generated code (lm-eval's own switch)
