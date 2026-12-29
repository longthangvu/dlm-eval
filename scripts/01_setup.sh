#!/usr/bin/env bash
# Set up TVM and the Python environment for this repository. See docs/01_setup.md.
#
#   scripts/01_setup.sh <cuda|metal>                     # clone apache/tvm at the pin, patch, build
#   scripts/01_setup.sh <cuda|metal> --tvm-src DIR       # patch and build an existing apache/tvm clone
#   scripts/01_setup.sh <cuda|metal> --reuse-env FILE    # use a TVM that is already built (no build)
#
# Default and --tvm-src:
#   1. Clone apache/tvm at patches/PIN:tvm_base with its submodules into 3rdparty/tvm (default), or use
#      DIR, which must be a clean checkout of tvm_base with submodules.
#   2. Apply patches/tvm/*.patch to TVM and patches/tvm-tirx/*.patch to 3rdparty/tvm-tirx (git apply;
#      no commits). A rerun on an already patched tree skips this step.
#   3. Build with configs/tvm/<preset>.cmake (cmake -C, Ninja).
#   4. Create the venv (.venv, or $VENV) and install tvm-ffi from the checkout plus env/requirements*.
#      Metal: build .run/libdlmsignpost.dylib (the traced profiles' os_signpost ranges).
#   5. Write env.local.sh. Every script sources it.
# --reuse-env FILE sources FILE (it must put tvm and tvm_tirx on PYTHONPATH), records which TVM it
# finds and whether it equals patches/PIN:tvm_head, and writes env.local.sh to source FILE. It also lists the pinned
# requirements the reused environment lacks (installs nothing) and, on Metal, builds the signpost library.
#
# Env: DLMEVAL_PRESET (the machine preset env.local.sh selects, configs/presets.toml; default: the
#      generic <cuda|metal> one; with --reuse-env, written only when set), CUDA_ARCH (required for cuda),
#      CUDA_HOME, LLVM_CONFIG, JOBS, PYTHON (for a new venv), VENV, SKIP_VENV=1.
set -euo pipefail

usage() { sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
preset="${1:-}"; shift || true
case "$preset" in cuda|metal) ;; *) usage ;; esac
src="" reuse=""
while [ $# -gt 0 ]; do
  case "$1" in
    --tvm-src) src="$(cd "${2:?}" && pwd)"; shift 2 ;;
    --reuse-env) reuse="$(cd "$(dirname "${2:?}")" && pwd)/$(basename "$2")"; shift 2 ;;
    *) usage ;;
  esac
done
[ -n "$src" ] && [ -n "$reuse" ] && usage

root="$(cd "$(dirname "$0")/.." && pwd)"
pin() { sed -n "s/^$1=//p" "$root/patches/PIN"; }
patchset_sha() { cat "$root"/patches/tvm/*.patch "$root"/patches/tvm-tirx/*.patch | shasum -a 256 | cut -d' ' -f1; }
envfile="$root/env.local.sh"

# Records which TVM a Python environment imports and how it relates to the pin.
tvm_report() {  # <tvm-dir>
  local tvm="$1" tirx="$1/3rdparty/tvm-tirx" state
  if git -C "$tvm" diff --quiet "$(pin tvm_head)" -- 2>/dev/null \
     && git -C "$tirx" diff --quiet "$(pin tirx_head)" -- 2>/dev/null; then
    state="equal to tvm_head/tirx_head (patches/PIN)"
  elif [ -f "$(git -C "$tvm" rev-parse --absolute-git-dir 2>/dev/null)/dlmeval-patches" ]; then
    state="tvm_base + patches $(cat "$(git -C "$tvm" rev-parse --absolute-git-dir)/dlmeval-patches")"
  else
    state="NOT the pinned tree: results are not comparable with the published ones"
  fi
  echo "# TVM: $tvm"
  echo "#   HEAD $(git -C "$tvm" rev-parse HEAD 2>/dev/null || echo '?'); $state"
}

# Metal: the os_signpost library of the traced profiles (dlmeval/profile/ranges.py), built here, never committed.
signpost_lib() {
  [ "$preset" = metal ] || return 0
  local src="$root/dlmeval/profile/signpost.c" lib="$root/.run/libdlmsignpost.dylib"
  mkdir -p "$root/.run"
  if [ ! -f "$lib" ] || [ "$src" -nt "$lib" ]; then
    clang -O2 -dynamiclib -o "$lib" "$src"
    echo "built $lib"
  fi
}

# --reuse-env: report the pinned requirements the reused environment lacks or has at another version (it is not
# changed here; install what is missing into it yourself).
check_requirements() {
  local f
  for f in "$root/env/requirements.txt" "$root/env/requirements-$([ "$preset" = cuda ] && echo cuda || echo mps).txt"; do
    python - "$f" <<'PY'
import re, sys
from importlib import metadata
miss, other = [], []
for line in open(sys.argv[1]):
    line = line.split("#")[0].strip()
    m = re.match(r"([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*(?:(==|>=)\s*([^\s;]+))?", line)
    if not line or line.startswith("-") or not m:
        continue
    name, op, want = m.groups()
    if ";" in line:  # an environment marker, e.g. python_version < "3.11"
        try:
            from packaging.markers import Marker
            if not Marker(line.split(";", 1)[1]).evaluate():
                continue
        except ImportError:
            pass
    try:
        have = metadata.version(name)
    except metadata.PackageNotFoundError:
        miss.append(line)
        continue
    if op == "==" and have.split("+")[0] != want:
        other.append(f"{name} {have} (pinned {want})")
for x in miss:
    print(f"# MISSING  {x}")
for x in other:
    print(f"# version  {x}")
if miss:
    print(f"# install into the reused environment: python -m pip install " + " ".join(repr(x) for x in miss))
PY
  done
}

if [ -n "$reuse" ]; then
  # shellcheck disable=SC1090
  . "$reuse"
  tvm_py="$(python -c 'import tvm, os; print(os.path.dirname(os.path.dirname(os.path.dirname(tvm.__file__))))')"
  {
    echo "# Generated by scripts/01_setup.sh $preset --reuse-env $reuse"
    tvm_report "$tvm_py"
    echo ". \"$reuse\""
    echo "export DLMEVAL_BACKEND=$preset"
    [ -n "${DLMEVAL_PRESET:-}" ] && echo "export DLMEVAL_PRESET=$DLMEVAL_PRESET"
    echo "export PYTHONPATH=\"$root\${PYTHONPATH:+:\$PYTHONPATH}\""
  } > "$envfile"
  cat "$envfile"
  echo "wrote $envfile"
  check_requirements
  signpost_lib
  exit 0
fi

# The pins in env/ need Python 3.12: check before the clone and the build, not after.
if [ "${SKIP_VENV:-0}" != 1 ]; then
  py="${VENV:-$root/.venv}/bin/python"
  [ -x "$py" ] || py="${PYTHON:-python3}"
  "$py" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || {
    echo "$py is older than Python 3.12, which the pinned requirements (env/) need. Set PYTHON to a newer one," >&2
    echo "or use --reuse-env with an environment you prepared (docs/01_setup.md)." >&2
    exit 1; }
fi

# ---- 1. checkout --------------------------------------------------------------------------------
tvm="${src:-$root/3rdparty/tvm}"
if [ -z "$src" ] && [ ! -d "$tvm/.git" ] && [ ! -f "$tvm/.git" ]; then
  git clone --filter=blob:none "$(pin tvm_repo)" "$tvm"
  git -C "$tvm" checkout -q "$(pin tvm_base)"
  git -C "$tvm" submodule update --init --recursive
fi
tirx="$tvm/3rdparty/tvm-tirx"
[ -f "$tirx/CMakeLists.txt" ] || { echo "$tvm has no 3rdparty/tvm-tirx; run: git -C $tvm submodule update --init --recursive" >&2; exit 1; }

# ---- 2. patches ---------------------------------------------------------------------------------
marker="$(git -C "$tvm" rev-parse --absolute-git-dir)/dlmeval-patches"
want="$(patchset_sha)"
if [ "$(cat "$marker" 2>/dev/null)" = "$want" ]; then
  echo "patches already applied ($want)"
else
  [ "$(git -C "$tvm" rev-parse HEAD)" = "$(pin tvm_base)" ] && [ "$(git -C "$tirx" rev-parse HEAD)" = "$(pin tirx_base)" ] || {
    echo "$tvm is not at patches/PIN tvm_base/tirx_base; check them out first." >&2; exit 1; }
  git -C "$tvm" diff --quiet && git -C "$tirx" diff --quiet || {
    echo "$tvm has local changes (an older patch set?). Restore it and rerun:" >&2
    echo "  git -C $tirx checkout -- . && git -C $tvm checkout -- . && $0 $preset${src:+ --tvm-src $src}" >&2
    exit 1; }
  for p in "$root"/patches/tvm/*.patch; do git -C "$tvm" apply "$p"; done
  for p in "$root"/patches/tvm-tirx/*.patch; do git -C "$tirx" apply "$p"; done
  echo "$want" > "$marker"
  echo "patches applied ($want)"
fi

# ---- 3. build -----------------------------------------------------------------------------------
build="$tvm/build"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)}"
cmake -S "$tvm" -B "$build" -G Ninja -C "$root/configs/tvm/$preset.cmake"
cmake --build "$build" --parallel "$JOBS"

# ---- 4. venv ------------------------------------------------------------------------------------
venv="${VENV:-$root/.venv}"
if [ "${SKIP_VENV:-0}" != 1 ]; then
  [ -x "$venv/bin/python" ] || "${PYTHON:-python3}" -m venv "$venv"
  pip=("$venv/bin/python" -m pip install -q)
  "${pip[@]}" --upgrade pip
  "${pip[@]}" "$tirx/3rdparty/tvm-ffi"
  case "$preset" in
    cuda) "${pip[@]}" -r "$root/env/requirements-cuda.txt"
          nvcc="$(sed -n 's/^CMAKE_CUDA_COMPILER:[A-Z]*=//p' "$build/CMakeCache.txt")"
          "${pip[@]}" "cuda-bindings==$("$nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p').*" ;;
    metal) "${pip[@]}" -r "$root/env/requirements-mps.txt" ;;
  esac
  "${pip[@]}" -r "$root/env/requirements.txt"
fi

signpost_lib

# ---- 5. env.local.sh ----------------------------------------------------------------------------
nvcc="$(sed -n 's/^CMAKE_CUDA_COMPILER:[A-Z]*=//p' "$build/CMakeCache.txt")"
{
  echo "# Generated by scripts/01_setup.sh $preset${src:+ --tvm-src $src}"
  tvm_report "$tvm"
  echo "export DLMEVAL_BACKEND=$preset"
  echo "export DLMEVAL_PRESET=${DLMEVAL_PRESET:-$preset}"
  echo "export TVM_TIRX_LIBRARY_PATH=\"$build/lib\""
  echo "export PYTHONPATH=\"$root:$tvm/python:$tirx/python\${PYTHONPATH:+:\$PYTHONPATH}\""
  [ -n "$nvcc" ] && echo "export PATH=\"$(dirname "$nvcc"):\$PATH\""
  echo "[ -x \"$venv/bin/python\" ] && export PATH=\"$venv/bin:\$PATH\""
} > "$envfile"
# shellcheck disable=SC1090
. "$envfile"
python - "$preset" <<'EOF'
import sys
import tvm, tvm_ffi, tvm_tirx
print("tvm:", tvm.__file__)
for f in ["target.build.llvm", "target.build.cuda", "target.build.metal", "relax.ext.cublas"]:
    print(f"  {f:20s} {'yes' if tvm_ffi.get_global_func(f, allow_missing=True) else 'no'}")
dev = tvm_tirx.cuda(0) if sys.argv[1] == "cuda" else tvm_tirx.metal(0)
print(f"  {sys.argv[1]}(0).exist {dev.exist}")
sys.exit(0 if dev.exist else 1)
EOF
echo "wrote $envfile. Next: scripts/00_smoke.sh"
