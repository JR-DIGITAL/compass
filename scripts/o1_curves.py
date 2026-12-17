"""O1: false-positive rate against recall per product and window (plan 4d O1, 4f item 8).

Inputs are the GS rq1_eval outputs (common units of the four G products, --units-from,
shared matched-area share): per product the units parquet of the window XGB
(units_<config>_window_<a>-<b>.parquet, one row per held-out unit with its mean
probability) and the result JSON <config>/window_<a>-<b>.json (own t*, matched-area
threshold, bootstrap fingerprints). Sets (plan 4f item 8: field sets, COLD-CI, forest only):

    field_sets  Ghana farms and other-land-use points + CSSVD held-out plots
    coldci      the COLD-CI set (cocoa and background)
    forest      the map-derived forest blocks (forest_bg_holdout), negatives only, pixel
                level only (a forest unit is a 2 km block that mixes classes; as
                rq1_eval.forty_class_fpr): its pixel FPR is drawn against the field-set
                pixel recall at the same threshold. Needs --pixels; without it the panel
                is omitted (logged). With --pixels the per-ForTy-class forest pixel FPR at
                t_op, own t*, matched area and the OOF 90/95 % recall thresholds is read
                from <pixels dir>/o2_eval.json into o1_points.csv (set forest_forty_<class>).

Sites: a unit is called cocoa when its mean probability is >= t (one rule for points and
polygons; the rq1_eval primary row uses a majority vote for polygons, so the curve points
can differ slightly from the GS table at the same t). Pixels: with --pixels LABEL=<dir>,
the pixels_<config>_window_<w>.npz of operating_threshold.py eval --save-pixels (the
same sets and units).

Every curve is computed on the threshold grid 0, 0.001, ..., 1; the FPR at a recall level r
is the FPR at the highest grid t whose recall reaches r. Bands: the same per bootstrap
draw, with the GS draws (compass_eval.make_draws on the set's cells, --bootstrap/--seed;
each set's fingerprint must equal the GS file's, else the script refuses), and the 2.5 and
97.5 percentiles over the draws per recall level. The forest set uses the map_derived
draws (forest and WorldCover cells), paired by draw index with the field-set draws: the
two sets are drawn independently, so its band is a joint bootstrap of two independent
samples (column band_note).
The unit_id lists of every set must be the same across the products (common units).

Marked points per curve: own t* and matched area (from the GS JSON) and, with
--t-op LABEL=<t_op json> (operating_threshold.py t-op), t_op; recall and FPR at each with
intervals; the 90 % and 95 % recall levels are rows of the curve table.

Outputs under --out
    o1_curves.csv   product, window, set, level, recall_target, threshold, fpr, fpr_lo,
                    fpr_hi, n_pos, n_neg
    o1_points.csv   product, window, set, level, op, threshold, recall (+ci), fpr (+ci)
    o1_curves_sites.pdf (+ .png), o1_curves_pixels.pdf when --pixels is given
    o1_meta.json    inputs, fingerprints, unit counts

    uv run python scripts/o1_curves.py --product AEF=data/results/h200_g/GS_aef \\
        --product TESSERA=data/results/h200_g/GS_tessera \\
        --product OlmoEarth=data/results/h200_g/GS_olmo --out data/results/O1_curves
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_eval as ce  # noqa: E402

T0 = time.time()
THR = np.round(np.arange(1001) * 0.001, 10)
RECALL_TARGETS = np.round(np.arange(0.50, 1.0 + 1e-9, 0.005), 4)
MARK_RECALLS = (0.90, 0.95)
# O1 set -> (label, components, the rq1_eval set whose draws it uses)
O1_SETS = {
    "field_sets": (
        "field sets",
        ("ghana_cocoa_holdout", "ghana_bg_holdout", "cssvd_cocoa_holdout"),
        "field_sets",
    ),
    "coldci": ("COLD-CI set", ("coldci_cocoa_holdout", "coldci_bg_holdout"), "coldci"),
    "forest": ("ForTy forest", ("forest_bg_holdout",), "map_derived"),
}
DRAW_SETS = {
    "field_sets": ("ghana_cocoa_holdout", "ghana_bg_holdout", "cssvd_cocoa_holdout"),
    "coldci": ("coldci_cocoa_holdout", "coldci_bg_holdout"),
    "map_derived": ("forest_bg_holdout", "worldcover_bg_holdout"),
}
NEG_ONLY = {"forest": "field_sets"}  # negatives-only set -> the set its recall comes from
PIXEL_ONLY = {"forest"}  # block units mix classes: no site level
FORTY_OPS = ("t_op", "own_t_star", "matched_area", "oof_recall_90", "oof_recall_95")
JOINT_NOTE = "joint bootstrap: field-set and map-derived draws independent, paired by draw index"
WINDOWS = ("2019-2021", "2023-2025")
C_INK = "#52514e"
GRID_C = "#e6e5e1"
# one palette with scripts/fig_curves_v2.py (PRODUCTS there); other products take EXTRA_COLORS
PRODUCT_COLORS = {"AEF": "#0072B2", "TESSERA": "#E69F00", "OlmoEarth": "#CC3311"}
EXTRA_COLORS = ["#009988", "#8a5cc2", "#CC79A7"]
OP_MARKERS = {"own_t_star": ("o", "training threshold"),
              "matched_area": ("s", "area-matched threshold"),
              "t_op": ("D", "operating threshold")}  # fmt: skip


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------------------
def counts_ge(
    score: np.ndarray, cell: np.ndarray, n_cells: int, grid: np.ndarray = THR
) -> np.ndarray:
    """(n_cells, len(grid)) counts of the items per cell with score >= grid[j]."""
    T = len(grid)
    k = np.searchsorted(grid, np.asarray(score, dtype=np.float64), side="right")  # grid pts <= s
    H = np.bincount(np.asarray(cell, np.int64) * (T + 1) + k, minlength=n_cells * (T + 1))
    H = H.reshape(n_cells, T + 1).astype(np.float64)
    cge = np.cumsum(H[:, ::-1], axis=1)[:, ::-1]  # items with k' >= j
    return cge[:, 1:]  # k' > j  <=>  score >= grid[j]


def rate_curves(
    score: np.ndarray, y: np.ndarray, cell: np.ndarray, W: np.ndarray, grid: np.ndarray = THR
) -> dict[str, np.ndarray | None]:
    """Per weight row (B x n_cells): recall and FPR at each threshold (B x T); None
    for a class with no item."""
    y = np.asarray(y).astype(bool)
    n_cells = W.shape[1]
    Wf = W.astype(np.float64)
    out: dict[str, np.ndarray | None] = {}
    for name, m in (("recall", y), ("fpr", ~y)):
        if not m.any():
            out[name] = None
            continue
        ge = counts_ge(score[m], cell[m], n_cells, grid)
        tot = np.bincount(cell[m], minlength=n_cells).astype(np.float64)
        num, den = Wf @ ge, Wf @ tot
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(den[:, None] > 0, num / den[:, None], np.nan)
    return out


def fpr_at_recall(
    recall: np.ndarray, fpr: np.ndarray, targets: np.ndarray, grid: np.ndarray = THR
) -> tuple[np.ndarray, np.ndarray]:
    """(B x R) FPR and threshold at the highest grid t whose recall reaches each target
    (recall is non-increasing in t, so those t form a prefix of the grid)."""
    recall = np.atleast_2d(recall)
    fpr = np.atleast_2d(fpr)
    j = np.stack([(recall >= r - 1e-12).sum(axis=1) - 1 for r in targets], axis=1)  # (B, R)
    jj = np.maximum(j, 0)
    f = np.take_along_axis(fpr, jj, axis=1)
    f = np.where(j >= 0, f, np.nan)
    t = np.where(j >= 0, grid[jj], np.nan)
    return f, t


def rates_at(score, y, cell, W, t: float) -> dict[str, np.ndarray | None]:
    """(B,) recall and FPR at one threshold."""
    r = rate_curves(score, y, cell, W, np.array([t]))
    return {k: (None if v is None else v[:, 0]) for k, v in r.items()}


def ci(x: np.ndarray | None) -> tuple[float | None, float | None]:
    if x is None:
        return None, None
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return None, None
    lo, hi = np.percentile(v, ce.CI_LEVEL)
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------
def read_units(results: Path, config: str, window: str) -> pd.DataFrame:
    return pd.read_parquet(results / f"units_{config}_window_{window}.parquet")


def unit_set(df: pd.DataFrame, comps: tuple[str, ...]) -> pd.DataFrame:
    return df[df["component"].isin(comps)].reset_index(drop=True)


def set_draws(df: pd.DataFrame, draw_set: str, n: int, seed: int) -> ce.Draws:
    cells = unit_set(df, DRAW_SETS[draw_set])["cell"].astype(str).to_numpy()
    return ce.make_draws(cells, n, seed)


def cell_index(draws: ce.Draws, cells: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(draws.cells, np.asarray(cells).astype(str))
    pos = np.minimum(pos, draws.cells.size - 1)
    if not np.array_equal(draws.cells[pos], np.asarray(cells).astype(str)):
        raise ValueError("cells outside the draws")
    return pos


def check_fingerprint(draws: ce.Draws, ref: dict, draw_set: str, where: str) -> None:
    s = (ref.get("sets") or {}).get(draw_set)
    if s is None:
        raise SystemExit(f"{where}: the GS file has no set {draw_set}")
    want = s["bootstrap"]["fingerprint"]
    if draws.fingerprint != want:
        raise SystemExit(
            f"{where}: draws of {draw_set} have fingerprint {draws.fingerprint}, the GS file "
            f"{want} (other units, --bootstrap or --seed)"
        )


def parse_kv(items: list[str] | None) -> dict[str, Path]:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = Path(v)
    return out


# --------------------------------------------------------------------------------------
# One product and window
# --------------------------------------------------------------------------------------
def level_items(
    level: str, df: pd.DataFrame | None, pix: Any, o1: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(score, y, cells as str) of one O1 set at a level."""
    comps = O1_SETS[o1][1]
    if level == "sites":
        u = unit_set(df, comps)
        return u["mean_prob"].to_numpy(), u["y"].to_numpy(), u["cell"].astype(str).to_numpy()
    if pix is None:
        return None
    draw_set = O1_SETS[o1][2]
    if f"{draw_set}__proba" not in pix.files:
        return None
    names = list(pix["component_names"].astype(str))
    comp = pix[f"{draw_set}__component"]
    m = np.isin(comp, [names.index(c) for c in comps])
    cells = pix[f"{draw_set}__cells"].astype(str)[pix[f"{draw_set}__cell"][m]]
    return pix[f"{draw_set}__proba"][m].astype(np.float64), pix[f"{draw_set}__y"][m], cells


def product_window(
    label: str,
    results: Path,
    config: str,
    window: str,
    n_draws: int,
    seed: int,
    t_op: float | None,
    pix_dir: Path | None,
) -> tuple[list[dict], list[dict], dict, dict]:
    """Curve rows, point rows, per-set unit ids and meta of one product and window."""
    ref = json.loads((results / config / f"window_{window}.json").read_text())
    thr = {k: float(v) for k, v in ref["thresholds"].items() if v is not None}
    if t_op is not None:
        thr["t_op"] = float(t_op)
    df = read_units(results, config, window)
    pix = None
    if pix_dir is not None:
        p = pix_dir / f"pixels_{config}_window_{window}.npz"
        pix = np.load(p, allow_pickle=False) if p.exists() else None
    draws = {}
    for ds, comps in DRAW_SETS.items():
        if not df["component"].isin(comps).any():
            continue  # no held-out units of this set (its O1 sets are skipped)
        draws[ds] = set_draws(df, ds, n_draws, seed)
        check_fingerprint(draws[ds], ref, ds, f"{label} {window}")
    ids = {o1: sorted(unit_set(df, O1_SETS[o1][1])["unit_id"].astype(str)) for o1 in O1_SETS}
    curves: list[dict] = []
    points: list[dict] = []
    meta = {"thresholds": thr, "fingerprints": {k: d.fingerprint for k, d in draws.items()}}
    for level in ("sites", "pixels"):
        cache: dict[str, dict] = {}
        for o1, (_, _, ds) in O1_SETS.items():
            if level == "sites" and o1 in PIXEL_ONLY:
                continue
            if o1 in PIXEL_ONLY and pix is None:
                _log(f"{label} {window}: {o1} panel omitted (pixel level only; needs --pixels)")
                continue
            items = level_items(level, df, pix, o1) if ds in draws else None
            if items is None or not len(items[0]):
                continue
            score, y, cells = items
            d = draws[ds]
            cidx = cell_index(d, cells)
            ones = np.ones((1, d.cells.size), dtype=d.weights.dtype)
            pt = rate_curves(score, y, cidx, ones)
            reps = rate_curves(score, y, cidx, d.weights)
            cache[o1] = {"pt": pt, "reps": reps, "score": score, "y": y, "cidx": cidx, "d": d}
        for o1 in O1_SETS:
            if o1 not in cache:
                continue
            c = cache[o1]
            src = NEG_ONLY.get(o1)
            if src is not None and src not in cache:
                continue
            rec_pt = (cache[src] if src else c)["pt"]["recall"]
            rec_reps = (cache[src] if src else c)["reps"]["recall"]
            f_pt, t_pt = fpr_at_recall(rec_pt, c["pt"]["fpr"], RECALL_TARGETS)
            f_reps, _ = fpr_at_recall(rec_reps, c["reps"]["fpr"], RECALL_TARGETS)
            for i, r in enumerate(RECALL_TARGETS):
                lo, hi = ci(f_reps[:, i])
                curves.append({
                    "product": label, "window": window, "set": o1, "level": level,
                    "recall_from": src or o1, "recall_target": float(r),
                    "threshold": None if np.isnan(t_pt[0, i]) else float(t_pt[0, i]),
                    "fpr": None if np.isnan(f_pt[0, i]) else float(f_pt[0, i]),
                    "fpr_lo": lo, "fpr_hi": hi,
                    "n_pos": int((cache[src] if src else c)["y"].sum()),
                    "n_neg": int((c["y"] == 0).sum()),
                    "band_note": JOINT_NOTE if src else "",
                })  # fmt: skip
            for op, t in thr.items():
                base = cache[src] if src else c
                rr = rates_at(base["score"], base["y"], base["cidx"], base["d"].weights, t)
                rp = rates_at(base["score"], base["y"], base["cidx"],
                              np.ones((1, base["d"].cells.size)), t)  # fmt: skip
                fr = rates_at(c["score"], c["y"], c["cidx"], c["d"].weights, t)
                fp = rates_at(c["score"], c["y"], c["cidx"], np.ones((1, c["d"].cells.size)), t)
                rlo, rhi = ci(rr["recall"])
                flo, fhi = ci(fr["fpr"])
                points.append({
                    "product": label, "window": window, "set": o1, "level": level, "op": op,
                    "threshold": t, "recall": float(rp["recall"][0]), "recall_lo": rlo,
                    "recall_hi": rhi, "fpr": float(fp["fpr"][0]), "fpr_lo": flo, "fpr_hi": fhi,
                    "band_note": JOINT_NOTE if src else "",
                })  # fmt: skip
    if pix_dir is not None:
        points += forty_points(label, window, pix_dir)
    return curves, points, ids, meta


def forty_points(label: str, window: str, pix_dir: Path) -> list[dict]:
    """Forest pixel FPR per ForTy class at the fixed points, from the eval JSON
    (operating_threshold.py eval: map_derived forest_forty_class)."""
    p = pix_dir / "o2_eval.json"
    if not p.exists():
        _log(f"{label} {window}: no {p}; no ForTy class rows")
        return []
    doc = json.loads(p.read_text())
    fc = (((doc.get("windows") or {}).get(window) or {}).get("sets") or {}).get("map_derived")
    fc = (fc or {}).get("forest_forty_class")
    if not fc:
        return []
    rows = []
    for op in FORTY_OPS:
        blk = fc["operating_points"].get(op)
        if blk is None:
            continue
        for cls, v in blk["fpr"].items():
            lo, hi = v["ci95"]
            rows.append({
                "product": label, "window": window, "set": f"forest_forty_{cls}",
                "level": "pixels", "op": op, "threshold": blk["threshold"], "recall": None,
                "recall_lo": None, "recall_hi": None, "fpr": v["point"], "fpr_lo": lo,
                "fpr_hi": hi, "band_note": "cluster bootstrap of the map-derived set",
            })  # fmt: skip
    return rows


# --------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------
def _style(ax) -> None:
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot(
    curves: pd.DataFrame, points: pd.DataFrame, level: str, path: Path, png: bool = True
) -> None:
    """The curve figure of one level; the PDF has no creation date, so a redraw of the same
    data gives the same file. png: also a 150 dpi preview next to it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cv = curves[curves["level"] == level]
    if cv.empty:
        return
    pts = points[points["level"] == level]
    sets = [s for s in O1_SETS if (cv["set"] == s).any()]
    windows = [w for w in WINDOWS if (cv["window"] == w).any()]
    products = list(dict.fromkeys(cv["product"]))
    extra = iter(EXTRA_COLORS)
    colors = {p: PRODUCT_COLORS.get(p) or next(extra) for p in products}
    rate = "Detection rate" if level == "sites" else "Recall"
    # font sizes and TrueType fonts of scripts/fig_curves_v2.py (same figure width, so the same size in print)
    rc = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
          "pdf.fonttype": 42}  # fmt: skip
    with plt.rc_context(rc):
        _draw(plt, cv, pts, sets, windows, products, colors, rate, path, png)


def _draw(plt, cv, pts, sets, windows, products, colors, rate, path, png) -> None:
    fig, axes = plt.subplots(
        len(sets), len(windows), figsize=(3.4 * len(windows) + 0.4, 2.8 * len(sets) + 0.4),
        squeeze=False,
    )  # fmt: skip
    for r, s in enumerate(sets):
        for c, w in enumerate(windows):
            ax = axes[r, c]
            for p in products:
                d = cv[(cv["set"] == s) & (cv["window"] == w) & (cv["product"] == p)]
                if d.empty:
                    continue
                x = 100 * d["recall_target"].to_numpy()
                ax.fill_between(x, 100 * d["fpr_lo"].astype(float), 100 * d["fpr_hi"].astype(float),
                                color=colors[p], alpha=0.18, lw=0)  # fmt: skip
                ax.plot(x, 100 * d["fpr"].astype(float), color=colors[p], lw=1.6, label=p)
                q = pts[(pts["set"] == s) & (pts["window"] == w) & (pts["product"] == p)]
                for _, row in q.iterrows():
                    mk = OP_MARKERS.get(row["op"])
                    if mk is None or row["recall"] < RECALL_TARGETS[0]:
                        continue
                    ax.plot(100 * row["recall"], 100 * row["fpr"], mk[0], ms=5, mfc="white",
                            mec=colors[p], mew=1.3)  # fmt: skip
            for rr in MARK_RECALLS:
                ax.axvline(100 * rr, color=C_INK, lw=0.7, ls=":")
            ax.set_xlim(100 * RECALL_TARGETS[0], 100)
            ax.set_ylim(0, 100)
            ax.grid(color=GRID_C, lw=0.6)
            _style(ax)
            if r == 0:
                ax.set_title(f"Applied to {w.replace('-', '\u2013')}")
            if c == 0:
                ax.set_ylabel(f"False-positive rate,\n{O1_SETS[s][0]} (%)")
            src = NEG_ONLY.get(s, s)
            ax.set_xlabel(f"{rate}, {O1_SETS[src][0]} (%)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    for _op, (m, name) in OP_MARKERS.items():
        if (pts["op"] == _op).any():
            h.append(plt.Line2D([], [], ls="", marker=m, mfc="white", mec=C_INK, label=name))
            lab.append(name)
    axes[0, 0].legend(h, lab, frameon=False, loc="upper left")
    # no title inside the figure: bands, dotted lines and markers are named in the caption
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", action="append", required=True, help="LABEL=<GS_<e> folder>")
    ap.add_argument("--t-op", action="append", default=None, help="LABEL=<t_op json>")
    ap.add_argument("--pixels", action="append", default=None,
                    help="LABEL=<operating_threshold eval --save-pixels folder>")  # fmt: skip
    ap.add_argument("--config", default="2019-2021_xgb")
    ap.add_argument("--windows", default=",".join(WINDOWS))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    products = parse_kv(args.product)
    t_ops = {k: float(json.loads(v.read_text())["t_op"]["threshold"])
             for k, v in parse_kv(args.t_op).items()}  # fmt: skip
    pixels = parse_kv(args.pixels)
    unknown = (set(t_ops) | set(pixels)) - set(products)
    if unknown:
        raise SystemExit(f"--t-op/--pixels for unknown products {sorted(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    curves: list[dict] = []
    points: list[dict] = []
    meta: dict[str, Any] = {"products": {k: str(v) for k, v in products.items()},
                            "t_op": t_ops, "config": args.config,
                            "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed},
                            "per": {}}  # fmt: skip
    for w in args.windows.split(","):
        ids_ref: dict[str, list[str]] | None = None
        for label, res in products.items():
            c, p, ids, m = product_window(label, res, args.config, w, args.bootstrap,
                                          args.seed, t_ops.get(label), pixels.get(label))  # fmt: skip
            if ids_ref is None:
                ids_ref = ids
            else:
                for s, v in ids.items():
                    if v != ids_ref[s]:
                        raise SystemExit(
                            f"{label} {w} {s}: other units than the first product (not the "
                            "common units: give the GS outputs)"
                        )
            curves += c
            points += p
            meta["per"][f"{label}/{w}"] = {**m, "n_units": {s: len(v) for s, v in ids.items()}}
            at = {r["recall_target"]: r for r in c if r["level"] == "sites"
                  and r["set"] == "field_sets"}  # fmt: skip
            _log(
                f"{label} {w}: field-set sites FPR at 90/95 % recall "
                f"{at[0.9]['fpr']:.3f}/{at[0.95]['fpr']:.3f}"
            )
    write_csv(args.out / "o1_curves.csv", curves)
    write_csv(args.out / "o1_points.csv", points)
    cdf, pdf = pd.DataFrame(curves), pd.DataFrame(points)
    plot(cdf, pdf, "sites", args.out / "o1_curves_sites.pdf")
    if (cdf["level"] == "pixels").any():
        plot(cdf, pdf, "pixels", args.out / "o1_curves_pixels.pdf")
    meta["elapsed_s"] = time.time() - T0
    (args.out / "o1_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
