#!/usr/bin/env bash
# history/e34/copy.sh <round1|round0>
#
# A copy of this repository's committed tree (HEAD) with the decoding loop patched back to an earlier
# E3.4 round: round1 = round1.patch; round0 = round1.patch, then round0.patch. Prints the copy's path,
# <DLMEVAL_OUT>/e34/src/<round>_<commit>. The copy's SOURCE file names the commit and the patches
# (dlmeval.presets.code_commit reports it). An existing copy of the same source is reused, never changed.
set -euo pipefail
round=${1:?usage: history/e34/copy.sh <round1|round0>}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
case $round in
  round1) patches=(round1.patch) ;;
  round0) patches=(round1.patch round0.patch) ;;
  *) echo "copy.sh: round1 or round0, not '$round'" >&2; exit 2 ;;
esac
: "${DLMEVAL_OUT:?source env.local.sh first}"
commit=$(git -C "$repo" rev-parse --short=12 HEAD)
source_line="$commit"
for p in "${patches[@]}"; do
  sha=$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()[:12])' "$here/$p")
  source_line+=" + history/e34/$p (sha256 $sha)"
done
dest="$DLMEVAL_OUT/e34/src/${round}_$commit"
if [ -e "$dest" ]; then
  if [ "$(cat "$dest/SOURCE" 2>/dev/null)" = "$source_line" ]; then echo "$dest"; exit 0; fi
  echo "copy.sh: $dest exists with another SOURCE" >&2; exit 1
fi
if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
  echo "copy.sh: note: uncommitted changes are not in the copy (it is made from HEAD $commit)" >&2
fi
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d "$dest.tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
git -C "$repo" archive HEAD | tar -x -C "$tmp"
for p in "${patches[@]}"; do
  patch -p1 -s -N -d "$tmp" < "$here/$p" || { echo "copy.sh: $p does not apply to $commit" >&2; exit 1; }
done
printf '%s\n' "$source_line" > "$tmp/SOURCE"
mv "$tmp" "$dest"
trap - EXIT
echo "$dest"
