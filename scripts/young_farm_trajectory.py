"""Do the extra cocoa pixels of our xgb map look like young cocoa on recently cleared land?

Diagnostic for a sweep run (first written for the B1 AEF run), following
scripts/kalischek_band_check.py. On the systematic AOI sample our xgb window model
(2019-2021) calls about 36% cocoa at its own t*, the Kalischek 2023 map (imagery Oct
2018 to Dec 2021) about 23% at P >= 0.65. The "ours_only" pixels carry twice the Hansen
loss rate of pixels both maps call cocoa.

Hypothesis: part of ours_only is cocoa planted on land cleared shortly before or during
2019-2021, too young for Kalischek to see as mature cocoa. If so, the per-year cocoa
probability of those pixels should rise over 2019-2025 as the canopy closes, and pixels
cleared in 2019-2021 should start low and end high. Confusion with degraded forest or
other tree crops predicts flat or falling trajectories.

What it does
------------
1. Per-year cocoa probability 2019..2025 for every AOI sample pixel with the pooled
   single-year xgb model (model_2019-2021_pooled_xgb.joblib, one year's 64-d embedding
   in, threshold = its own t* from data/results/B1_aef/2019-2021_pooled_xgb/pooled_2021.json).
2. Forward-window probabilities with the window xgb model (model_2019-2021_xgb.joblib)
   for windows 2019-2021 .. 2023-2025 (own t* from 2019-2021_xgb/window_2019-2021.json).
3. Strata from the band check: window xgb 2019-2021 >= t* versus Kalischek P >= 0.65,
   giving ours_only / both / kalischek_only / neither, each split by Hansen loss bin.
   Pixels without Kalischek data (P x 100 == 255) or with an all-zero embedding in any
   year are dropped; pixels without Hansen lossyear (< 0) are dropped from loss bins.

Inputs (required: --run, --results, --sample; the old B1 paths are in the help texts)
------
* --run: the pooled and window models of --heads (one head, default xgb; the text above
  names xgb), own t* from --results (<results>/<config_key>/...json)
* --sample: the product's AOI sample .npz (embeddings (M, 7, D), years)
* --aux (required): aux_pixels.npz of kalischek_band_check.py on the same run and sample
  (same row order: Kalischek P x 100, WorldCover,
  Hansen treecover2000 / lossyear / datamask, <head>_window_* probabilities, which must
  equal this run's window model to 1e-5)

Outputs (--out, required)
-------
trajectory_tables.json      all tables below
young_farm_trajectory.md    the same as Markdown
  (a) per stratum x loss bin: n, mean P per year, share >= pooled t* per year; and the
      window model's forward windows (mean P, share >= window t*)
  (b) trajectory shape: mean P 2025 - 2019, 2025 - 2021, share rising / falling by more
      than 0.2 between 2021 and 2025; per single loss year 2019..2024 per stratum
  (c) controls: mature cocoa (both, no loss) and forest (neither, WorldCover tree, no
      loss), with per-pixel year-to-year noise (SD over years, mean |P_y - P_{y-1}|)
  (e) ours_only by treecover2000 bin (0-30, 30-60, 60-100) x loss bin
trajectories.png            panel per stratum, line per loss bin, mean with 10-90% band
loss_year_2019_2021.png     one line per clearing year 2019/2020/2021, ours_only and both
probs.npz                   per-pixel per-year pooled and window probabilities (valid rows)

Usage
-----
    uv run python scripts/young_farm_trajectory.py --run RUN --results GH_aef \
        --sample data/results/aoi_sample_aef_2019-2025.npz --aux DIR/aux_pixels.npz --out DIR [--heads xgb]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import rq1_eval as rq  # noqa: E402

# The old capped B1 inputs, named in the help texts only (--run/--results/--sample required)
RUN = REPO / "data/aef/yrwindow_20261011_091359"
B1 = REPO / "data/results/B1_aef"
NPZ = REPO / "data/results/aoi_sample_aef_2019-2025.npz"
K_T = 65  # Kalischek P x 100 threshold
JUMP = 0.2  # rise / fall threshold between 2021 and 2025
STRATA = ("ours_only", "both", "kalischek_only", "neither")
LOSS_BINS = (
    ("no loss", 0, 0),
    ("2001-2012", 1, 12),
    ("2013-2018", 13, 18),
    ("2019-2021", 19, 21),
    ("2022-2024", 22, 24),
)
TC_BINS = (("0-30", 0, 29), ("30-60", 30, 59), ("60-100", 60, 100))
WC_TREE = 10

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def f3(v: float) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.3f}"


def pc(v: float) -> str:
    return "" if v is None or not np.isfinite(v) else f"{100 * v:.1f}"


def own_t_star(results: Path, key: str, name: str) -> float:
    ev = json.loads((results / key / f"{name}.json").read_text())
    return float(ev["thresholds"]["own_t_star"])


def cell(P: np.ndarray, m: np.ndarray, t: float, labels: list) -> dict:
    """Stats of the (N, T) probability matrix P over rows m; columns labelled by labels."""
    n = int(m.sum())
    if n == 0:
        return {"n": 0}
    x = P[m]
    return {
        "n": n,
        "mean": dict(zip(labels, map(float, x.mean(0)), strict=True)),
        "share_ge_t": dict(zip(labels, map(float, (x >= t).mean(0)), strict=True)),
        "p10": dict(zip(labels, map(float, np.percentile(x, 10, axis=0)), strict=True)),
        "p90": dict(zip(labels, map(float, np.percentile(x, 90, axis=0)), strict=True)),
    }


def shape(P: np.ndarray, m: np.ndarray, years: list[int]) -> dict:
    """Trajectory shape of the per-year matrix P (N, 7) over rows m."""
    n = int(m.sum())
    if n == 0:
        return {"n": 0}
    x = P[m]
    i19, i21, i25 = years.index(2019), years.index(2021), years.index(2025)
    d2125 = x[:, i25] - x[:, i21]
    return {
        "n": n,
        "d_2025_2019": float((x[:, i25] - x[:, i19]).mean()),
        "d_2025_2021": float(d2125.mean()),
        "rise_gt_0.2_2021_2025": float((d2125 > JUMP).mean()),
        "fall_gt_0.2_2021_2025": float((d2125 < -JUMP).mean()),
        "sd_over_years": float(x.std(axis=1).mean()),
        "mean_abs_step": float(np.abs(np.diff(x, axis=1)).mean()),
    }


def loss_mask(ly: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return (ly >= lo) & (ly <= hi)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help=f"sweep run folder (old B1: {RUN})")
    ap.add_argument(
        "--results",
        type=Path,
        required=True,
        help=f"the run's own-unit rq1_eval output (old B1: {B1})",
    )
    ap.add_argument(
        "--sample",
        type=Path,
        required=True,
        help=f"the product's AOI sample .npz (AEF: {NPZ})",
    )
    ap.add_argument(
        "--aux",
        type=Path,
        required=True,
        help="aux_pixels.npz of kalischek_band_check.py on the same run and sample",
    )
    ap.add_argument(
        "--heads",
        default="xgb",
        help="the one head whose pooled and window models are used (default xgb)",
    )
    ap.add_argument(
        "--out", type=Path, required=True, help="output folder (not the staged rq1_eval output)"
    )
    args = ap.parse_args(argv)
    heads = rq.parse_heads(args.heads)
    if len(heads) != 1:
        raise SystemExit("--heads: give one head (the trajectory check uses one model pair)")
    args.head = heads[0]
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    head = args.head
    rq.check_results_run(args.results, args.run)
    train = rq.training_years(rq.load_spec(rq.DEFAULT_SPEC))
    pooled_m = rq.find_model(args.run, head, "pooled", train)
    window_m = rq.find_model(args.run, head, "concat", train)
    pooled_key, window_key = pooled_m["config_key"], window_m["config_key"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    z = np.load(args.sample, allow_pickle=False)
    emb, years = z["embeddings"], [int(y) for y in z["years"]]
    a = np.load(args.aux, allow_pickle=False)
    M = len(emb)
    if len(a["kalischek_p100"]) != M or not np.array_equal(a["row"], z["row"]):
        raise SystemExit("aux_pixels.npz is not row-aligned with the AOI sample")
    log(f"AOI sample {M:,} pixels, years {years}")

    t_pool = own_t_star(args.results, pooled_key, f"pooled_{train[-1]}")
    t_win = own_t_star(args.results, window_key, "window_2019-2021")
    log(f"pooled {head} t* {t_pool:.4f}, window {head} t* {t_win:.4f}")

    # -- predictions ------------------------------------------------------------
    pooled = joblib.load(pooled_m["path"])
    Py = np.empty((M, len(years)), dtype=np.float32)
    for i, y in enumerate(years):
        Py[:, i] = rq.predict(pooled, emb, years, rq.Input(f"pooled_{y}", "year", (y,)), 100_000)
        log(
            f"  pooled {head} {y}: mean {Py[:, i].mean():.3f}, share >= t* {np.mean(Py[:, i] >= t_pool):.3f}"
        )
    window = joblib.load(window_m["path"])
    wins = [[s, s + 1, s + 2] for s in range(years[0], years[-1] - 1)]
    wlab = [f"{w[0]}-{w[-1]}" for w in wins]
    Pw = np.empty((M, len(wins)), dtype=np.float32)
    for i, w in enumerate(wins):
        Pw[:, i] = rq.predict(window, emb, years, rq.window_input(w), 100_000)
        log(f"  window {head} {wlab[i]}: share >= t* {np.mean(Pw[:, i] >= t_win):.3f}")
    for i, k in ((0, f"{head}_window_2019_2021"), (len(wins) - 1, f"{head}_window_2023_2025")):
        if k not in a.files:
            raise SystemExit(f"{args.aux} holds no {k} (made with another --map-head?)")
        dmax = float(np.abs(Pw[:, i] - a[k]).max())
        log(f"  check vs aux {k}: max |diff| {dmax:.2e}")
        if dmax > 1e-5:
            raise SystemExit(f"{args.aux} {k} differs from this run's model (max {dmax:.2e})")
    emb_ok = ~np.any(np.all(emb == 0, axis=2), axis=1)
    del emb

    # -- strata -----------------------------------------------------------------
    k = a["kalischek_p100"]
    valid = (k != 255) & emb_ok
    log(f"valid pixels (Kalischek data, embedding in every year): {valid.sum():,}")
    k, Py, Pw = k[valid], Py[valid], Pw[valid]
    ly = a["lossyear"][valid].astype(int)
    tc = a["treecover2000"][valid].astype(int)
    wc = a["worldcover"][valid]
    ours = Pw[:, 0] >= t_win
    kal = k >= K_T
    smask = {
        "ours_only": ours & ~kal,
        "both": ours & kal,
        "kalischek_only": ~ours & kal,
        "neither": ~ours & ~kal,
    }
    for s, m in smask.items():
        log(f"  {s}: {m.sum():,} ({m.mean():.3f})")
    has_h = ly >= 0
    lmask = {name: has_h & loss_mask(ly, lo, hi) for name, lo, hi in LOSS_BINS}
    lmask["all"] = np.ones(len(ly), bool)

    ylab = [str(y) for y in years]
    res: dict = {
        "meta": {
            "pooled_model": pooled_key,
            "pooled_t_star": t_pool,
            "window_model": window_key,
            "window_t_star": t_win,
            "kalischek_threshold": K_T / 100,
            "n_sample": M,
            "n_valid": int(valid.sum()),
            "n_no_hansen": int((~has_h).sum()),
            "strata_share": {s: float(m.mean()) for s, m in smask.items()},
        }
    }

    # (a) per-year and forward-window cells ------------------------------------
    log("(a) stratum x loss bin")
    res["a_pooled_per_year"] = {
        s: {lb: cell(Py, sm & lm, t_pool, ylab) for lb, lm in lmask.items()}
        for s, sm in smask.items()
    }
    res["a_window_forward"] = {
        s: {lb: cell(Pw, sm & lm, t_win, wlab) for lb, lm in lmask.items()}
        for s, sm in smask.items()
    }

    # (b) shapes ---------------------------------------------------------------
    log("(b) trajectory shape")
    res["b_shape"] = {
        s: {lb: shape(Py, sm & lm, years) for lb, lm in lmask.items()} for s, sm in smask.items()
    }
    single = list(range(2019, 2025))
    res["b_single_loss_year"] = {
        s: {
            str(y): {
                **cell(Py, sm & (ly == y - 2000), t_pool, ylab),
                **shape(Py, sm & (ly == y - 2000), years),
            }
            for y in single
        }
        for s, sm in smask.items()
    }

    # (c) controls -------------------------------------------------------------
    log("(c) controls")
    ctrl = {
        "mature cocoa (both, no loss)": smask["both"] & lmask["no loss"],
        "forest (neither, WorldCover tree, no loss)": smask["neither"]
        & lmask["no loss"]
        & (wc == WC_TREE),
        "ours_only, no loss": smask["ours_only"] & lmask["no loss"],
        "ours_only, loss 2019-2021": smask["ours_only"] & lmask["2019-2021"],
    }
    res["c_controls"] = {
        c: {**cell(Py, m, t_pool, ylab), **shape(Py, m, years)} for c, m in ctrl.items()
    }

    # (e) ours_only by treecover2000 --------------------------------------------
    log("(e) ours_only by treecover2000")
    oo = smask["ours_only"]
    res["e_ours_only_treecover"] = {
        tb: {
            lb: {
                **cell(Py, oo & lm & (tc >= lo) & (tc <= hi), t_pool, ylab),
                **shape(Py, oo & lm & (tc >= lo) & (tc <= hi), years),
            }
            for lb, lm in lmask.items()
        }
        for tb, lo, hi in TC_BINS
    }

    (out / "trajectory_tables.json").write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(
        out / "probs.npz",
        valid_index=np.flatnonzero(valid),
        **{f"pooled_{head}": Py, f"window_{head}": Pw},
        pooled_years=np.array(years),
        window_labels=np.array(wlab),
    )

    # -- Markdown ---------------------------------------------------------------
    log("markdown")
    md = [
        f"# Young-farm trajectory check ({args.run.name}, pooled {head} per year)",
        "",
        f"Strata: window {head} 2019-2021 >= t* {t_win:.4f} versus Kalischek P >= 0.65."
        f" Per-year probabilities from the pooled single-year {head} (t* {t_pool:.4f})."
        f" Valid pixels {valid.sum():,} of {M:,} (Kalischek data and embedding in every"
        f" year); {(~has_h).sum():,} without Hansen lossyear are only in 'all'.",
        "",
    ]

    def year_rows(tab: dict, labels: list[str], key: str, fmt) -> list[list]:
        rows = []
        for s in STRATA:
            for lb in [*[b[0] for b in LOSS_BINS], "all"]:
                c = tab[s][lb]
                rows.append([s, lb, c["n"], *[fmt(c[key][yl]) if c["n"] else "" for yl in labels]])
        return rows

    md += [f"## (a1) Pooled {head}: mean probability per year", ""]
    md += [
        md_table(
            ["stratum", "loss", "n", *ylab], year_rows(res["a_pooled_per_year"], ylab, "mean", f3)
        ),
        "",
    ]
    md += [f"## (a2) Pooled {head}: % >= t* {t_pool:.3f} per year", ""]
    md += [
        md_table(
            ["stratum", "loss", "n", *ylab],
            year_rows(res["a_pooled_per_year"], ylab, "share_ge_t", pc),
        ),
        "",
    ]
    md += [f"## (a3) Window {head} forward windows: mean probability", ""]
    md += [
        md_table(
            ["stratum", "loss", "n", *wlab], year_rows(res["a_window_forward"], wlab, "mean", f3)
        ),
        "",
    ]
    md += [f"## (a4) Window {head} forward windows: % >= t* {t_win:.3f}", ""]
    md += [
        md_table(
            ["stratum", "loss", "n", *wlab],
            year_rows(res["a_window_forward"], wlab, "share_ge_t", pc),
        ),
        "",
    ]

    shp_h = [
        "n",
        "dP 2025-2019",
        "dP 2025-2021",
        "% rise >0.2",
        "% fall >0.2",
        "SD over yrs",
        "mean |step|",
    ]

    def shp_row(c: dict) -> list:
        if not c["n"]:
            return [0, "", "", "", "", "", ""]
        return [
            c["n"],
            f"{c['d_2025_2019']:+.3f}",
            f"{c['d_2025_2021']:+.3f}",
            pc(c["rise_gt_0.2_2021_2025"]),
            pc(c["fall_gt_0.2_2021_2025"]),
            f3(c["sd_over_years"]),
            f3(c["mean_abs_step"]),
        ]

    md += [f"## (b1) Trajectory shape (pooled {head}), rise/fall between 2021 and 2025", ""]
    rows = [
        [s, lb, *shp_row(res["b_shape"][s][lb])]
        for s in STRATA
        for lb in [*[b[0] for b in LOSS_BINS], "all"]
    ]
    md += [md_table(["stratum", "loss", *shp_h], rows), ""]
    md += ["## (b2) Single Hansen loss year: mean pooled probability per year and shape", ""]
    rows = []
    for s in STRATA:
        for y in single:
            c = res["b_single_loss_year"][s][str(y)]
            if not c["n"]:
                rows.append([s, y, 0] + [""] * (len(ylab) + 3))
                continue
            rows.append(
                [
                    s,
                    y,
                    c["n"],
                    *[f3(c["mean"][yl]) for yl in ylab],
                    f"{c['d_2025_2019']:+.3f}",
                    pc(c["rise_gt_0.2_2021_2025"]),
                    pc(c["fall_gt_0.2_2021_2025"]),
                ]
            )
    md += [md_table(["stratum", "loss year", "n", *ylab, "dP 25-19", "% rise", "% fall"], rows), ""]

    md += [f"## (c) Controls and noise level (pooled {head})", ""]
    md += [
        "SD over yrs = per-pixel SD of the 7 yearly probabilities, averaged; mean |step| ="
        " mean absolute change between consecutive years.",
        "",
    ]
    rows = [[c, *[f3(v["mean"][yl]) for yl in ylab]] for c, v in res["c_controls"].items()]
    md += [md_table(["control", *ylab], rows), ""]
    rows = [[c, *shp_row(v)] for c, v in res["c_controls"].items()]
    md += [md_table(["control", *shp_h], rows), ""]

    md += ["## (e) ours_only by Hansen treecover2000 bin", ""]
    rows = []
    for tb, _, _ in TC_BINS:
        for lb in [*[b[0] for b in LOSS_BINS], "all"]:
            c = res["e_ours_only_treecover"][tb][lb]
            if not c["n"]:
                continue
            rows.append(
                [
                    tb,
                    lb,
                    c["n"],
                    *[f3(c["mean"][yl]) for yl in ylab],
                    f"{c['d_2025_2019']:+.3f}",
                    f"{c['d_2025_2021']:+.3f}",
                    pc(c["rise_gt_0.2_2021_2025"]),
                    pc(c["fall_gt_0.2_2021_2025"]),
                ]
            )
    md += [
        md_table(
            ["treecover2000", "loss", "n", *ylab, "dP 25-19", "dP 25-21", "% rise", "% fall"], rows
        ),
        "",
    ]
    (out / "young_farm_trajectory.md").write_text("\n".join(md) + "\n")

    # -- figures ----------------------------------------------------------------
    log("figures")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4c4c4c", "#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, s in zip(axes, STRATA, strict=False):
        for (lb, _, _), col in zip(LOSS_BINS, colors, strict=False):
            c = res["a_pooled_per_year"][s][lb]
            if c["n"] < 30:
                continue
            mu = [c["mean"][yl] for yl in ylab]
            ax.fill_between(
                years,
                [c["p10"][yl] for yl in ylab],
                [c["p90"][yl] for yl in ylab],
                color=col,
                alpha=0.10,
            )
            ax.plot(years, mu, "-o", ms=3, color=col, label=f"{lb} (n={c['n']:,})")
        ax.axhline(t_pool, color="k", ls=":", lw=0.8)
        ax.set_title(f"{s} (n={int(smask[s].sum()):,})")
        ax.set_xlabel("year")
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel(f"pooled {head} cocoa probability (mean, 10-90% band)")
    fig.suptitle("Per-year cocoa probability by stratum and Hansen loss bin (dotted: pooled t*)")
    fig.tight_layout()
    fig.savefig(out / "trajectories.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, s in zip(axes, ("ours_only", "both"), strict=False):
        for y, col in zip((2019, 2020, 2021), colors[1:], strict=False):
            c = res["b_single_loss_year"][s][str(y)]
            if not c["n"]:
                continue
            ax.fill_between(
                years,
                [c["p10"][yl] for yl in ylab],
                [c["p90"][yl] for yl in ylab],
                color=col,
                alpha=0.10,
            )
            ax.plot(
                years,
                [c["mean"][yl] for yl in ylab],
                "-o",
                ms=3,
                color=col,
                label=f"loss {y} (n={c['n']:,})",
            )
            ax.axvline(y, color=col, ls="--", lw=0.7)
        for lab, cc_, ls in (
            ("mature cocoa (both, no loss)", "k", "-"),
            ("forest (neither, WorldCover tree, no loss)", "0.5", "-"),
        ):
            ctl = res["c_controls"][lab]
            ax.plot(
                years,
                [ctl["mean"][yl] for yl in ylab],
                ls,
                color=cc_,
                lw=1,
                label=lab.split(" (")[0],
            )
        ax.axhline(t_pool, color="k", ls=":", lw=0.8)
        ax.set_title(s)
        ax.set_xlabel("year")
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel(f"pooled {head} cocoa probability")
    fig.suptitle("Pixels cleared in 2019, 2020, 2021 (Hansen lossyear; dashed: clearing year)")
    fig.tight_layout()
    fig.savefig(out / "loss_year_2019_2021.png", dpi=150)
    plt.close(fig)
    log(f"done: {out}")


if __name__ == "__main__":
    main()
