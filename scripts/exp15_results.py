"""Read experiment 15 bench rows and profile summaries. Prints a table. Writes under user/experiments/exp_15/ when that tree exists."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sllm.config import load_config
from sllm.storage import Storage

CONFIG = "configs/exp15.yaml"
OUT = Path("user/experiments/exp_15")


def _rows(storage: Storage, job: str) -> list[dict]:
    rel = f"runs/{job}/results/bench.jsonl"
    if not storage.exists(rel):
        return []
    rows = []
    for line in storage.ensure_local(rel).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _profiles(storage: Storage, job: str) -> list[dict]:
    names = [n for n in storage.list(f"runs/{job}/profiles") if n.endswith(".json")]
    out = []
    for name in names:
        out.append(json.loads(storage.ensure_local(f"runs/{job}/profiles/{name}").read_text(encoding="utf-8")))
        out[-1]["file"] = name
    return out


def main() -> int:
    cfg = load_config(CONFIG)
    storage = Storage(cfg["local"], cfg["remote"])
    lines = ["| Variant | In flight | Steady tok/s | Wall tok/s |", "|---|---:|---:|---:|"]
    blob = {"jobs": {}}
    pending = False
    for job in cfg["jobs"]:
        if not storage.exists(f"runs/{job}/DONE") and not storage.exists(f"runs/{job}/results/bench.jsonl"):
            pending = True
            lines.append(f"| {job} | | pending | |")
            continue
        rows = [r for r in _rows(storage, job) if r.get("mode") == "production"]
        profiles = _profiles(storage, job)
        blob["jobs"][job] = {"rows": rows, "profiles": profiles, "done": storage.exists(f"runs/{job}/DONE")}
        if not rows:
            pending = True
        for row in rows:
            steady = row.get("steady_output_tokens_per_s")
            wall = row.get("output_tokens_per_s")
            lines.append(
                f"| {row.get('variant')} | {row.get('in_flight')} | {steady if steady is not None else ''} | {wall if wall is not None else ''} |"
            )
        for prof in profiles:
            graph = prof.get("cuda_graph") or {}
            lines.append(f"| {prof.get('file')} graph max batch | {graph.get('max_batch')} | | |")
    text = "\n".join(lines) + "\n"
    print(text)
    if OUT.parent.is_dir():
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "tables.md").write_text(text, encoding="utf-8")
        (OUT / "results.json").write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    return 2 if pending else 0


if __name__ == "__main__":
    sys.exit(main())