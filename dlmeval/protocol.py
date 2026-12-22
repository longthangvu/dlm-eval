"""The frozen evaluation protocol (configs/protocol.toml; docs/05_end_to_end.md).

    python -m dlmeval.protocol              # the protocol's sha256 and version

`load()` returns the parsed file. `pin_datasets()` makes `datasets.load_dataset` use the protocol's revision for every
dataset it lists, unless the caller names one; dlmeval.run.lm_eval calls it before lm-eval loads any task.
"""

from __future__ import annotations

import functools

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (JetPack 6)
    import tomli as tomllib

from dlmeval import paths

PATH = paths.REPO / "configs" / "protocol.toml"


@functools.cache
def load() -> dict:
    return tomllib.loads(PATH.read_text(encoding="utf-8"))


def dataset_revisions() -> dict[str, str]:
    return dict(load()["request_set"]["datasets"])


def pin_datasets() -> None:
    import datasets  # noqa: PLC0415

    if getattr(datasets.load_dataset, "_dlmeval_pinned", False):
        return
    pins, orig = dataset_revisions(), datasets.load_dataset

    @functools.wraps(orig)
    def load_dataset(path, *args, **kwargs):
        if path in pins and kwargs.get("revision") is None:
            kwargs["revision"] = pins[path]
        return orig(path, *args, **kwargs)

    load_dataset._dlmeval_pinned = True
    datasets.load_dataset = load_dataset


if __name__ == "__main__":
    from dlmeval import manifest

    print(f"protocol {load()['meta']['version']} (frozen {load()['meta']['frozen']}) sha256 {manifest.protocol_sha256()}")
