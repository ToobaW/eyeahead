"""Shrink DriveMotion's fleet (BATON) sequences to what Phase 3 needs.

The full `motion/baton.tar` is about 13 GB, mostly whole-body keypoints. Phase 3 needs only the
time grid, head pose, CAN signals, the nose keypoint (a proxy for head translation in the
image), per-part validity and frame quality. This script streams the tar (no need to unpack it)
and writes compressed shards of those fields plus each sequence's metadata.

Needs only Python 3.10+ and numpy, so it runs anywhere the tar is:

    python3 scripts/compact_drivemotion.py --src path/to/baton.tar --out data/drivemotion/baton

`--src` may also be an unpacked folder. The output is about a few hundred megabytes. It stays
under data/, which is gitignored: DriveMotion files are never committed.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

FIELDS = ("t", "head", "can", "part_valid", "quality")
NOSE = 0  # COCO-WholeBody index of the nose keypoint


def _iter_tar(path: Path) -> Iterator[tuple[str, bytes]]:
    with tarfile.open(path, mode="r|*") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith((".npz", ".json")):
                handle = tar.extractfile(member)
                if handle is not None:
                    yield member.name, handle.read()


def _iter_dir(path: Path) -> Iterator[tuple[str, bytes]]:
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.name.endswith((".npz", ".json")):
            yield str(p.relative_to(path)), p.read_bytes()


def _stem(name: str) -> str:
    base = name.rsplit("/", 1)[-1]
    for suffix in (".meta.json", ".npz", ".json"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def compact(src: Path, out: Path, shard_size: int = 150) -> None:
    """Write shards `out_000.npz`, `out_001.npz`, ... with one record per sequence."""
    out.parent.mkdir(parents=True, exist_ok=True)
    items = _iter_tar(src) if src.is_file() else _iter_dir(src)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    metas: dict[str, str] = {}
    shard: list[str] = []
    n_shards = n_seq = 0

    def flush(names: list[str]) -> None:
        nonlocal n_shards
        if not names:
            return
        payload: dict[str, np.ndarray] = {"names": np.array(names)}
        for i, name in enumerate(names):
            for key, value in arrays.pop(name).items():
                payload[f"{i}/{key}"] = value
            payload[f"{i}/meta"] = np.array(metas.pop(name, "{}"))
        np.savez_compressed(f"{out}_{n_shards:03d}.npz", **payload)
        print(f"wrote {out}_{n_shards:03d}.npz ({len(names)} sequences)")
        n_shards += 1

    for name, data in items:
        stem = _stem(name)
        if name.endswith(".json"):
            metas[stem] = data.decode("utf-8")
            continue
        with np.load(io.BytesIO(data)) as d:
            rec = {k: d[k] for k in FIELDS if k in d.files}
            if "kpts" in d.files:
                rec["nose"] = d["kpts"][:, NOSE, :].astype(np.float32)
            if "mask" in d.files:
                rec["nose_valid"] = d["mask"][:, NOSE]
        for k in ("head", "can", "quality"):
            if k in rec:
                rec[k] = rec[k].astype(np.float32)
        arrays[stem] = rec
        shard.append(stem)
        n_seq += 1
        if len(shard) >= shard_size:
            # Metadata may come after its npz in the tar; keep the shard's metas until then.
            flush(shard)
            shard = []
    flush(shard)
    leftover = sorted(metas)
    if leftover:
        (out.parent / f"{out.name}_unmatched_meta.json").write_text(
            json.dumps({k: json.loads(metas[k]) for k in leftover})
        )
    print(f"done: {n_seq} sequences in {n_shards} shards")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, required=True, help="baton.tar or its unpacked folder")
    parser.add_argument("--out", type=Path, required=True, help="output prefix for the shards")
    parser.add_argument("--shard-size", type=int, default=150)
    args = parser.parse_args()
    compact(args.src, args.out, args.shard_size)


if __name__ == "__main__":
    main()
