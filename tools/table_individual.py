"""Rebuild the individual model performance table from the committed per-seed results.

Values are means and sample standard deviations (ddof=1) across the five
repetitions, in percent, rounded once with ROUND_HALF_UP.

    python tools/table_individual.py
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

REL = Path(__file__).resolve().parents[1] / "reports" / "extended_v3_nine_models_audited"
MODELS = ["convnext", "effnetv2", "deit3", "clip", "siglip2", "openclipconv", "dinov2", "dinov3", "dinov3conv"]


def fmt(x):
    return str(Decimal(repr(float(x) * 100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def main():
    rep = pd.read_csv(REL / "repeated_performance.csv", float_precision="round_trip")
    rep = rep[rep.config.isin(MODELS)]
    assert rep.groupby(["dataset", "config"]).seed.nunique().eq(5).all()
    stats = rep.groupby(["dataset", "config"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
    header = ["Model", "Checkpoint key", "TrashNet accuracy", "TrashNet macro-F1", "RealWaste accuracy", "RealWaste macro-F1"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for i, m in enumerate(MODELS, 1):
        cells = [f"M{i}", m]
        for ds in ("trashnet", "realwaste"):
            for metric in ("accuracy", "macro_f1"):
                mean, sd = stats.loc[(ds, m), (metric, "mean")], stats.loc[(ds, m), (metric, "std")]
                cells.append(f"{fmt(mean)} +/- {fmt(sd)}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
