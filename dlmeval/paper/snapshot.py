"""Copy a result file into <paper>/data/ and record its provenance in <paper>/data/PROVENANCE.tsv.

Paper numbers come from a tracked snapshot, never from a results tree that later runs change. Usage:

    python -m dlmeval.paper.snapshot --paper-dir <paper> <result file> <name> --host orin --tvm-commit abc1234 \
        [--doc <run id, report directory or document that reports this result>]

`source` is recorded relative to the results root it lives under (DLMEVAL_OUT, DLMEVAL_HISTORY, artifacts).

Re-snapshotting a name replaces the file and its PROVENANCE.tsv row. It refuses a different
source under an existing name unless --force is given.
"""
import argparse
import csv
import datetime as dt
import hashlib
import shutil
import sys
from pathlib import Path

from dlmeval import paths

FIELDS = ["name", "source", "sha256", "host", "tvm_commit", "doc", "snapshot_at"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paper-dir", required=True, type=Path)
    p.add_argument("source", help="result file")
    p.add_argument("name", help="snapshot name, without extension")
    p.add_argument("--host", required=True)
    p.add_argument("--tvm-commit", required=True, help="the TVM commit the result was measured with")
    p.add_argument("--doc", default="", help="the run id, report or document that reports this result")
    p.add_argument("--force", action="store_true", help="allow a different source under an existing name")
    a = p.parse_args()

    DATA = a.paper_dir / "data"
    PROV = DATA / "PROVENANCE.tsv"
    src = Path(a.source)
    if not src.is_file():
        sys.exit(f"no such file: {src}")
    rel_src = paths.rel(src)
    rel_doc = a.doc
    dst = DATA / f"{a.name}{src.suffix}"

    rows = []
    if PROV.exists():
        with PROV.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    old = next((r for r in rows if r["name"] == a.name), None)
    if old and old["source"] != rel_src and not a.force:
        sys.exit(f"{a.name} already snapshots {old['source']}; pass --force to replace it")

    shutil.copyfile(src, dst)
    row = {
        "name": a.name,
        "source": rel_src,
        "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "host": a.host,
        "tvm_commit": a.tvm_commit,
        "doc": rel_doc,
        "snapshot_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    rows = [r for r in rows if r["name"] != a.name] + [row]
    with PROV.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["name"]))
    print(f"{dst}  sha256={row['sha256'][:12]}  {a.host}@{a.tvm_commit}")


if __name__ == "__main__":
    main()
