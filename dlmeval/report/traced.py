"""Run a report module and write its provenance from the files it actually read.

    python -m dlmeval.report.traced --prov <file.json> -- <module> [args...]

For the steps whose inputs are many and found by the module itself (the selector evaluation, the replays, the ledgers
and the principles analysis): the module runs in this process (runpy, as `python -m <module>` would), every file it
opens for reading is recorded, and on success `<file.json>` gets the dlmeval.report.prov record (script, code
commit, time, one entry per input with its sha256 and run id) plus the module's arguments (paths as the inputs'). Only data files count:
those under the repository (code excluded), DLMEVAL_OUT, DLMEVAL_HISTORY, DLMEVAL_ARTIFACTS or DLMEVAL_TUNE; a file
the module also writes (a cache such as the selector's per_doc.json, or its own outputs) is not an input. A failing
module writes nothing and keeps its exit code.
"""

from __future__ import annotations

import builtins
import io
import json
import runpy
import sys
from pathlib import Path

from dlmeval import paths
from dlmeval.report import prov

CODE = (".py", ".pyc", ".so")


def _roots() -> list[Path]:
    return [r.resolve() for r in (paths.REPO, paths.out(), paths.history(), paths.artifacts(), paths.tune()) if r]


def _data(p: Path, roots) -> bool:
    if p.suffix in CODE or (paths.REPO / "dlmeval") in p.parents:
        return False
    return any(r == p or r in p.parents for r in roots)


class Reads:
    """Context manager: the data files opened for reading (and those written) while active."""

    def __init__(self):
        self.read, self.written, self._roots = set(), set(), _roots()

    def _wrap(self, orig):
        def opener(file, mode="r", *a, **k):
            f = orig(file, mode, *a, **k)
            if isinstance(file, (str, Path)):
                p = Path(file).resolve()
                if _data(p, self._roots):
                    (self.written if any(c in mode for c in "wax+") else self.read).add(p)
            return f
        return opener

    def __enter__(self):
        self._saved = builtins.open, io.open
        builtins.open = io.open = self._wrap(self._saved[0])
        return self

    def __exit__(self, *exc):
        builtins.open, io.open = self._saved
        return False

    def inputs(self) -> list[Path]:
        return sorted(p for p in self.read - self.written if p.is_file())


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 4 or argv[0] != "--prov" or argv[2] != "--":
        raise SystemExit(__doc__)
    out, module, args = Path(argv[1]), argv[3], argv[4:]
    sys.argv = [module, *args]
    code = 0
    with Reads() as r:
        try:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            if not isinstance(e.code, (int, type(None))):
                print(e.code, file=sys.stderr)
    if code:
        return code
    out.parent.mkdir(parents=True, exist_ok=True)
    prov.write(out.parent, module, r.inputs(), name=out.name,
               args=[prov._rel(Path(x)) if x.startswith("/") else x for x in args])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
