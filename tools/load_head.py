import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

REL = Path(__file__).resolve().parents[1] / "reports" / "extended_v3_nine_models_audited"
MODELS = ["convnext", "effnetv2", "deit3", "clip", "siglip2", "openclipconv", "dinov2", "dinov3", "dinov3conv"]


def load_head(dataset, seed, model, outer, stage="outer"):
    folder = REL / dataset / f"seed_{seed}" / model / f"outer_{outer}"
    state = torch.load(folder / f"{stage}.pt", map_location="cpu", weights_only=True)
    dim, classes = state["1.weight"].shape[1], state["1.weight"].shape[0]
    head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))
    head.load_state_dict(state)
    head.eval()
    stats = np.load(folder / f"{stage}.npz")
    return head, stats["mean"], stats["scale"]


def predict(head, mean, scale, features):
    x = torch.as_tensor((np.asarray(features, dtype=np.float32) - mean) / scale, dtype=torch.float32)
    with torch.inference_mode():
        return head(x).softmax(1).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["trashnet", "realwaste"], default="trashnet")
    parser.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    parser.add_argument("--model", choices=MODELS, default="convnext")
    parser.add_argument("--outer", type=int, choices=range(5), default=0)
    parser.add_argument("--stage", default="outer")
    a = parser.parse_args()
    head, mean, scale = load_head(a.dataset, a.seed, a.model, a.outer, a.stage)
    folder = REL / a.dataset / f"seed_{a.seed}" / a.model / f"outer_{a.outer}"
    fits = json.loads((folder / "complete.json").read_text(encoding="utf8"))["fits"]
    fit = next(f for f in fits if f["stage"] == a.stage)
    print(head)
    print(f"trained for {fit['epoch']} epochs on folds {fit['refit_folds']}, predicts fold {fit['held']}")


if __name__ == "__main__":
    main()
