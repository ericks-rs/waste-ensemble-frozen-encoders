"""Download the nine timm checkpoints into the standard Hugging Face cache and check their SHA-256.

The feature extractor (reports/<run>/code/features.py) looks for each checkpoint in
~/.cache/huggingface/hub first, then in reports/<run>/weights/<model key>/model.safetensors.
run.ps1 sets HF_HUB_OFFLINE=1, so the checkpoints must be present before the run.

    python tools/fetch_checkpoints.py
"""
import csv
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

REGISTRY = Path(__file__).resolve().parents[1] / "reports" / "extended_v3_nine_models_audited" / "checkpoint_registry.csv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    with REGISTRY.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    mismatched = []
    for row in rows:
        path = None
        for filename in ("model.safetensors", "pytorch_model.bin"):
            try:
                path = hf_hub_download(row["checkpoint"], filename)
                break
            except EntryNotFoundError:
                continue
        if path is None:
            raise FileNotFoundError(row["checkpoint"])
        ok = sha256(path) == row["sha256"]
        print(f"{row['name']:<13} {row['checkpoint']:<48} {'sha256 ok' if ok else 'SHA-256 DIFFERS'}")
        if not ok:
            mismatched.append(row["name"])
    if mismatched:
        print("Checkpoints that differ from the registry:", ", ".join(mismatched))
        print("Place the recorded file at reports/<run>/weights/<model key>/model.safetensors to reproduce exactly.")


if __name__ == "__main__":
    main()
