"""Per-replicate results: one JSON line per run in data/runs_<model>.jsonl.gz.

`unpack(folder)` restores the one-file-per-run layout that `tabpfn_dr` reads
and writes, so that stored runs are reused and only missing ones are computed.
"""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ("tabpfn", "kumo-small", "kumo-large", "tabiclv2")


def read(name):
    """All records of data/<name>.jsonl.gz as a list of dictionaries."""
    with gzip.open(DATA / f"{name}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def unpack(folder, models=MODELS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = 0
    for m in models:
        for r in read(f"runs_{m}"):
            key = r.pop("key")
            (folder / f"{key}.json").write_text(json.dumps(r))
            n += 1
    return n
