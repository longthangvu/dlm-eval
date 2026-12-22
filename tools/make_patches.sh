#!/usr/bin/env bash
# Regenerate patches/tvm/ and patches/tvm-tirx/ from a development checkout of TVM.
#
#   tools/make_patches.sh <tvm-dir>
#
# <tvm-dir> is a clone of apache/tvm that holds the commits named in patches/PIN (tvm_base..tvm_head,
# and in 3rdparty/tvm-tirx tirx_base..tirx_head). Maintainers only: users apply the patches with
# scripts/01_setup.sh.
#
# - Merge commits are skipped (--no-merges): applied in order, the remaining commits give the same
#   tree as tvm_head.
# - Commits that only move the 3rdparty/tvm-tirx gitlink are dropped: the tvm-tirx patches replace
#   them.
# - A "[WIP]" subject prefix is removed.
# - The author line is replaced by PATCH_AUTHOR (default: a neutral project identity, so the published
#   patches carry no personal address). Commit dates and messages are kept.
# - Output is deterministic (--zero-commit, --no-signature), so an unchanged branch gives
#   byte-identical patches.
#
# Reads git objects only; never changes the checkout's branches, index or working tree.
set -euo pipefail

src="${1:?usage: $0 <tvm-dir>}"
root="$(cd "$(dirname "$0")/.." && pwd)"
pin() { sed -n "s/^$1=//p" "$root/patches/PIN"; }
tvm_base=$(pin tvm_base) tvm_head=$(pin tvm_head)
tirx_base=$(pin tirx_base) tirx_head=$(pin tirx_head)
tirx="$src/3rdparty/tvm-tirx"
author="${PATCH_AUTHOR:-dlm-tvm-eval <dlm-tvm-eval@users.noreply.invalid>}"
for c in "$tvm_base" "$tvm_head"; do git -C "$src" cat-file -e "$c^{commit}"; done
for c in "$tirx_base" "$tirx_head"; do git -C "$tirx" cat-file -e "$c^{commit}"; done

# One patch per commit, numbered in order, named from the (cleaned) subject.
emit() {  # <repo> <out-dir> <commit...>
  local repo="$1" out="$2"; shift 2
  local n=0 c subj name
  rm -f "$out"/*.patch
  for c in "$@"; do
    n=$((n + 1))
    subj=$(git -C "$repo" log -1 --format=%s "$c" | sed 's/^\[WIP\]//')
    name=$(printf '%04d-%s' "$n" "$(printf '%s' "$subj" | tr -c 'A-Za-z0-9._\n' '-' | tr -s '-' | sed 's/^-//; s/-$//' | cut -c1-60 | sed 's/-$//')")
    git -C "$repo" format-patch -1 "$c" --stdout --zero-commit --no-signature --no-numbered \
      | sed -e '/^Subject: /s/\[PATCH\] \[WIP\]/[PATCH] /' -e "1,/^\$/s/^From: .*/From: $author/" > "$out/$name.patch"
  done
  echo "$out: $n patches"
}

# TVM: non-merge commits, oldest first, minus gitlink-only ones.
keep=()
while read -r c; do
  files=$(git -C "$src" diff-tree --no-commit-id --name-only -r "$c")
  [ "$files" = "3rdparty/tvm-tirx" ] && continue
  keep+=("$c")
done < <(git -C "$src" rev-list --reverse --no-merges "$tvm_base..$tvm_head")
emit "$src" "$root/patches/tvm" "${keep[@]}"

mapfile -t tk < <(git -C "$tirx" rev-list --reverse --no-merges "$tirx_base..$tirx_head")
emit "$tirx" "$root/patches/tvm-tirx" "${tk[@]}"
