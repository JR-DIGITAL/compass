"""Curve figures of the SRS paper (v2) from the generated CSVs of scripts/paper_tables_v2.py.

transfer    paper_srs/figures_v2/rq3_ladder.pdf from paper_srs/tables_v2/rq3_ladder.csv: XGBoost
            trained on the Côte d'Ivoire labels plus a growing share of the Ghana training blocks
            (none, a tenth, a quarter, half, all). Detection rate on the Ghana farms (left) and
            false-positive rate on the surveyed non-cocoa sites of Ghana (right) at the area-matched
            threshold, one line per product through the mean of the draws, the draws as small
            markers, the base model dashed; top row 2019--2021, bottom row 2023--2025. Set for
            the text width of main.tex (13.8 cm) with 9 pt type, like labels.
labels      paper_srs/figures_v2/rq4_shares.pdf from paper_srs/tables_v2/rq4_ablation.csv: site AUROC
            on the field sets against the share of training labels used (5 to 100%, log axis), one
            line per product through the mean of the three draws, the draws as small markers; one
            panel per window.

    uv run python scripts/fig_curves_v2.py transfer
    uv run python scripts/fig_curves_v2.py labels
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper_srs" / "tables_v2"
FIGS = ROOT / "paper_srs" / "figures_v2"
PRODUCTS = {
    "aef": ("AEF", "#0072B2"),
    "tessera": ("TESSERA", "#E69F00"),
    "olmo": ("OlmoEarth", "#CC3311"),
}
WINDOWS = {"2019-2021": "2019\u20132021", "2023-2025": "2023\u20132025"}
TEXT_W = (
    390 / 72.27
)  # \textwidth of main.tex (elsarticle preprint, 12pt: 390 pt, 13.8 cm), in inches;
# figures are drawn at their printed size

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01, metadata={"CreationDate": None}
    )
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", pad_inches=0.01, dpi=150)
    print(f"wrote {FIGS / name}.pdf")


def transfer(_: argparse.Namespace) -> None:
    d = pd.read_csv(TABLES / "rq3_ladder.csv")
    d = d[(d["head"] == "xgb") & (d["threshold"] == "matched_area")]
    if d.empty:
        raise SystemExit("rq3_ladder.csv: no XGBoost rows at the area-matched threshold")
    lad = d[~d["base_model"].astype(bool)]
    base = d[d["base_model"].astype(bool)]
    fig, axes = plt.subplots(
        2, 2, figsize=(TEXT_W, 5.6), sharex=True, layout="constrained", squeeze=False
    )
    cols = (
        ("det", "Detection rate, Ghana farms (%)"),
        ("fpr", "False-positive rate, Ghana (%)"),
    )
    for i, (w, wt) in enumerate(WINDOWS.items()):
        for j, (metric, label) in enumerate(cols):
            ax = axes[i, j]
            for p, (name, c) in PRODUCTS.items():
                q = lad[(lad["product"] == p) & (lad["window"] == w)]
                if q.empty:
                    continue
                ax.scatter(
                    100 * q["ghana_fraction"], 100 * q[metric], s=16, color=c, alpha=0.45, lw=0
                )
                m = q.groupby("ghana_fraction")[metric].mean()
                ax.plot(
                    100 * m.index, 100 * m.to_numpy(), color=c, lw=1.6, marker="o", ms=4, label=name
                )
                b = base[(base["product"] == p) & (base["window"] == w)][metric]
                if len(b):
                    ax.axhline(100 * b.iloc[0], color=c, lw=1.0, ls="--")
            ax.set_title(f"Applied to {wt}")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3, lw=0.4)
            ax.margins(x=0.03)
            if i == 1:
                ax.set_xlabel("Ghana training blocks added (%)")
            ax.set_xticks([0, 10, 25, 50, 100])
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#52514e", lw=1.0, ls="--"))
    labels_.append("Base model")
    fig.legend(handles, labels_, loc="outside upper center", ncol=4, frameon=False)
    save(fig, "rq3_ladder")


def labels(_: argparse.Namespace) -> None:
    d = pd.read_csv(TABLES / "rq4_ablation.csv")
    # the shares plus the base model once (the base row is repeated under every axis)
    d = d[(d["set"] == "field_sets") & ((d["axis"] == "share") | (d["config"] == "base"))]
    d = d.drop_duplicates(subset=["product", "window", "config"])
    d = d.assign(share=pd.to_numeric(d["value"], errors="coerce").where(d["axis"] == "share", 1.0))
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.8), sharey=True, layout="constrained")
    for ax, (w, wt) in zip(axes, WINDOWS.items(), strict=True):
        for p, (name, c) in PRODUCTS.items():
            q = d[(d["product"] == p) & (d["window"] == w)]
            ax.scatter(100 * q["share"], q["auroc_site"], s=16, color=c, alpha=0.45, lw=0)
            m = q.groupby("share")["auroc_site"].mean()
            ax.plot(100 * m.index, m.to_numpy(), color=c, lw=1.6, marker="o", ms=3.5, label=name)
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 25, 50, 100])
        ax.set_xticklabels(["5", "10", "25", "50", "100"])
        ax.set_xlabel("Training labels used (%)")
        ax.set_title(f"Applied to {wt}")
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Site AUROC, field sets")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "rq4_shares")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("transfer")
    sub.add_parser("labels")
    args = ap.parse_args()
    {"transfer": transfer, "labels": labels}[args.cmd](args)


if __name__ == "__main__":
    main()
