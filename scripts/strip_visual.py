"""Remove vision-tower tensors from a safetensors checkpoint folder (pure Python, no torch needed).

    python -m scripts.strip_visual <checkpoint_dir>

The 9B base checkpoint carries a vision tower. vLLM started with --language-model-only does not load it and stops with
"There is no module or parameter named 'visual'". The language model's weights are untouched; only tensors whose
name contains ".visual." (or starts with "visual.") are dropped, the shard files are rewritten and
model.safetensors.index.json is updated. Writes strip_visual.json (what was removed) next to the weights.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path


def _is_visual(name: str) -> bool:
    return ".visual." in name or name.startswith("visual.")


def strip_shard(path: Path) -> list[str]:
    """Rewrite one safetensors file without the visual tensors. Returns the dropped names."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    meta = header.pop("__metadata__", None)
    drop = [k for k in header if _is_visual(k)]
    if not drop:
        return []
    data = memoryview(raw)[8 + n:]
    keep = sorted((k for k in header if k not in drop), key=lambda k: header[k]["data_offsets"][0])
    new_header: dict = {} if meta is None else {"__metadata__": meta}
    pos, chunks = 0, []
    for k in keep:
        a, b = header[k]["data_offsets"]
        new_header[k] = {**header[k], "data_offsets": [pos, pos + (b - a)]}
        chunks.append(data[a:b])
        pos += b - a
    blob = json.dumps(new_header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)  # header padded to a multiple of 8, as the safetensors writer does
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)) + blob)
        for c in chunks:
            fh.write(c)
    tmp.replace(path)
    return drop


def strip_visual(folder: str | Path) -> dict:
    folder = Path(folder)
    removed: dict[str, list[str]] = {}
    for shard in sorted(folder.glob("*.safetensors")):
        dropped = strip_shard(shard)
        if dropped:
            removed[shard.name] = dropped
    idx = folder / "model.safetensors.index.json"
    if idx.exists():
        index = json.loads(idx.read_text())
        wm = index.get("weight_map", {})
        index["weight_map"] = {k: v for k, v in wm.items() if not _is_visual(k)}
        idx.write_text(json.dumps(index, indent=2))
    out = {"removed_tensors": sum(len(v) for v in removed.values()), "shards": {k: len(v) for k, v in removed.items()}}
    (folder / "strip_visual.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(strip_visual(sys.argv[1]))
