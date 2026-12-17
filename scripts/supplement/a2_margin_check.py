"""A2: does the OlmoEarth v1.3 store jump at its 20.48 km inference-window edges?

Ai2 ran 2017-2023 with a 48 px inference margin and 2025 and most of 2024 without one
(OlmoEarth v1.3 provenance tables). Without a margin a window's edge pixels see less
context, so the embedding (and a map made from it) can jump where two windows meet. This
script measures that jump on a sample of window edges in the local mirror, for the same
edge segments in every year asked for, so the landscape is held fixed and only the year
(and with it the inference set-up) changes. The first year is the reference (default
2023, run with the margin).

Sample: pairs of neighbouring shards (one shard = one inference window, 2048 x 2048 px)
of one UTM zone that are on disk in every year; per pair one 256 px segment of the shared
edge (a random inner-chunk position along the edge, seeded) and a 512 px strip across it
(256 px into either window). Vertical edges (left/right windows) and horizontal edges
(top/bottom) are drawn in equal numbers. Control: the same strip across a line inside
the first window, 1024 + 128 px from its start (off the window centre, which is a shard
chunk boundary at 1024, and off any inner-chunk boundary), where there is no window edge.

Offsets o count pixels from the line: o = -1 is the last pixel of the first window,
o = 0 the first of the second. All on the dequantised 128-dim vectors, pairs with a
nodata pixel left out, means over the 256 positions along the line, then over segments.

1. Adjacent-pixel cosine distance d(k), k = 0 the pair (o = -1, o = 0) that straddles
   the line: edge (k = 0), near (1 <= |k| <= 8), interior (64 <= |k| <= 255), centre
   (the control strip, all k), edge/interior per segment (median).
2. Cross-edge lag test, L = 1, 4, 16, 64: cross = d(o = -L, o = +L) (straddles the
   line, 2L apart), same = mean of d(-3L, -L) and d(L, 3L) (same side, also 2L apart);
   excess = cross - same. A one-pixel seam (only the pixels at the edge differ) gives an
   excess at L = 1 only; a window-level offset (the two windows' embeddings differ as a
   whole) gives about the same excess at every L.
3. Year-difference profile: per pixel cosine distance between year Y and the reference
   year at offset o: at the edge (o = -1, 0), near (1 <= |o + 0.5| - 0.5 <= 8), interior
   (64..255 px in), and the mean over each window (side A: o < 0, side B: o >= 0).
   Edge degradation in Y shows as a peak at the edge; a window-level offset as a level
   difference between sides A and B that the reference year does not have.

With --model (a fitted pooled head, n_features_in 128, e.g. the GH run's
model_<cfg>_pooled_xgb.joblib), 1. and 2. also for the probability: |p(k) - p(k - 1)|
and |p(-L) - p(L)| against the same-side pairs.

    nice -n 19 uv run python scripts/supplement/a2_margin_check.py --n-edges 12 --out /tmp/a2 \\
        --model data/results/h200_gh/runs/olmo/yrwindow_20261101_070058_drop-galamsey/model_2019-2021_pooled_xgb.joblib

Writes <out>/a2_margin_check.json and a2_margin_check.txt. Reads ~3.4 MB per inner chunk
(zstd int8); one segment-year is 2 x 2 chunks for the edge and 3 x 2 for the control.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import olmo_store as ost  # noqa: E402

SEG = 256  # px along the line (one inner chunk) and px into either window
WINDOW = 2048
CONTROL = 1024 + 128  # control line, px from the start of the first window
NEAR = (1, 8)
INTERIOR = (64, 255)
LAGS = (1, 4, 16, 64)


def cos_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine distance of vector pairs (last axis); NaN where either is all zero (nodata)."""
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    ok = (na > 0) & (nb > 0)
    out = np.full(a.shape[:-1], np.nan, dtype=np.float64)
    out[ok] = 1.0 - (a[ok] * b[ok]).sum(-1) / (na[ok] * nb[ok])
    return out


def read_strip(z, t: int, line: int, along: int, vertical: bool) -> np.ndarray:
    """(SEG, 2 SEG, 128) float32: SEG px along the line (inner-chunk index `along`) by the
    pixels line - SEG .. line + SEG - 1 across it (axis 1; index SEG is o = 0). Vertical
    line: `line` is a column, else a row, of the zone grid."""
    c = z.reader.inner[3]
    lo, hi = line - SEG, line + SEG
    parts = []
    for k in range(lo // c, (hi - 1) // c + 1):
        cy, cx = (along, k) if vertical else (k, along)
        bands = [z.reader.chunk((t, b, cy, cx))[0] for b in range(2)]  # (64, c, c) each
        q = np.concatenate(bands, axis=0)  # (128, rows, cols)
        parts.append(q if vertical else q.transpose(0, 2, 1))  # (128, along, across)
    q = np.concatenate(parts, axis=2)[:, :, lo - (lo // c) * c :][:, :, : 2 * SEG]
    return ost.dequantize(np.moveaxis(q, 0, -1))


def nanmean(a: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """np.nanmean without the all-NaN warning (an all-nodata slice gives NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def adjacent(strip: np.ndarray, p: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """d(k) and |dp|(k) for the 2 SEG - 1 neighbour pairs across the strip (k = 0 at
    index SEG - 1), the mean along the line."""
    dk = nanmean(cos_dist(strip[:, :-1], strip[:, 1:]), axis=0)
    dp = None
    if p is not None:
        dp = nanmean(np.abs(np.diff(p, axis=1)), axis=0)
    return dk, dp


def lag_test(strip: np.ndarray, p: np.ndarray | None) -> dict:
    """{L: (cross, same, p_cross, p_same)} for the lags in LAGS (index SEG is o = 0)."""

    def d(a: int, b: int) -> float:
        return float(nanmean(cos_dist(strip[:, SEG + a], strip[:, SEG + b])))

    def dp(a: int, b: int) -> float:
        if p is None:
            return float("nan")
        return float(nanmean(np.abs(p[:, SEG + a] - p[:, SEG + b])))

    out = {}
    for L in LAGS:
        out[L] = (
            d(-L, L),
            (d(-3 * L, -L) + d(L, 3 * L)) / 2,
            dp(-L, L),
            (dp(-3 * L, -L) + dp(L, 3 * L)) / 2,
        )
    return out


def offset_summary(prof: np.ndarray) -> dict:
    """A profile over o = -SEG .. SEG - 1 (index SEG is o = 0): edge, near, interior,
    side A and side B means."""
    o = np.arange(-SEG, SEG)
    dist = np.where(o < 0, -o - 1, o)  # px into the window, 0 at the edge pixel
    return {
        "edge": float(nanmean(prof[dist == 0])),
        "near": float(nanmean(prof[(dist >= NEAR[0]) & (dist <= NEAR[1])])),
        "interior": float(nanmean(prof[(dist >= INTERIOR[0]) & (dist <= INTERIOR[1])])),
        "side_a": float(nanmean(prof[o < 0])),
        "side_b": float(nanmean(prof[o >= 0])),
    }


def pick_edges(st: ost.OlmoStore, zone: int, years: list[int], n: int, seed: int) -> list[dict]:
    """n segments (half vertical, half horizontal) on edges between shards present in all
    `years` in this zone, at a seeded random inner-chunk position along the edge."""
    z = st._zones[zone]
    per = z.reader.per_shard[2]  # inner chunks per shard side (8)
    sets = []
    for y in years:
        t = f"/c/{y - ost.FIRST_YEAR}/0/"  # the store's shard list (no second listing)
        keys = [k for k in st.shards if f"/utm{zone:02d}/" in k and t in k]
        sets.append({tuple(int(v) for v in k.split("/")[-2:]) for k in keys})
    common = set.intersection(*sets)
    rng = np.random.default_rng(seed)
    out = []
    for vertical, want in ((True, (n + 1) // 2), (False, n // 2)):
        pairs = sorted(
            s for s in common if ((s[0], s[1] + 1) if vertical else (s[0] + 1, s[1])) in common
        )
        if len(pairs) < want:
            raise SystemExit(f"only {len(pairs)} {'vertical' if vertical else 'horizontal'} pairs")
        for i in rng.choice(len(pairs), size=want, replace=False):
            sr, sc = pairs[int(i)]
            j = int(rng.integers(per))
            first = sc if vertical else sr  # shard index across the line (first window)
            out.append(
                {
                    "zone": zone,
                    "vertical": vertical,
                    "shard": [sr, sc],
                    "line": (first + 1) * WINDOW,
                    "control_line": first * WINDOW + CONTROL,
                    "along": (sr if vertical else sc) * per + j,
                }
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--years", default="2023,2024,2025", help="first = reference year")
    ap.add_argument("--zone", type=int, default=30)
    ap.add_argument("--n-edges", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--store", type=Path, default=None, help="default: olmo_store_path()")
    ap.add_argument("--model", type=Path, default=None, help="pooled head, 128 features")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    years = [int(y) for y in args.years.split(",")]
    ref_year = years[0]
    if args.store is None:
        from compass_embeddings import olmo_store_path

        args.store = olmo_store_path()
    st = ost.OlmoStore(years, args.store, dims=128, zones=(args.zone,), verbose=False)
    z = st._zones[args.zone]
    pipe = None
    if args.model is not None:
        import joblib

        pipe = joblib.load(args.model)
        est = pipe.steps[-1][1] if hasattr(pipe, "steps") else pipe
        if hasattr(est, "n_jobs"):
            est.set_params(n_jobs=args.threads)
        if getattr(pipe, "n_features_in_", 128) != 128:
            raise SystemExit(f"{args.model}: needs a pooled (128-feature) head")
    edges = pick_edges(st, args.zone, years, args.n_edges, args.seed)
    t0 = time.time()

    def predict(strip: np.ndarray) -> np.ndarray:
        flat = strip.reshape(-1, 128)
        p = np.full(len(flat), np.nan)
        ok = ~np.all(flat == 0, axis=1)
        if ok.any():
            p[ok] = pipe.predict_proba(np.asarray(flat[ok], dtype=np.float32))[:, 1]
        return p.reshape(strip.shape[:2])

    def one(e: dict) -> dict:
        """All metrics of one segment, every year."""
        res: dict = {}
        strips: dict = {}
        for y in years:
            t = z.years.index(y)
            for name, line in (("edge", e["line"]), ("control", e["control_line"])):
                strip = read_strip(z, t, line, e["along"], e["vertical"])
                p = predict(strip) if pipe is not None else None
                dk, dp = adjacent(strip, p)
                res[(y, name)] = {
                    "d": dk,
                    "dp": dp,
                    "lag": lag_test(strip, p),
                    "valid": float((~np.all(strip == 0, -1)).mean()),
                }
                strips[(y, name)] = strip
        for y in years[1:]:
            for name in ("edge", "control"):
                diff = nanmean(cos_dist(strips[(y, name)], strips[(ref_year, name)]), axis=0)
                res[(y, name)]["ydiff"] = diff
        return res

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        results = list(pool.map(one, edges))
    st.close()

    k = np.arange(-(SEG - 1), SEG)
    a = np.abs(k)

    def adj_summary(prof: np.ndarray) -> dict:
        return {
            "edge": float(prof[k == 0][0]),
            "near": float(nanmean(prof[(a >= NEAR[0]) & (a <= NEAR[1])])),
            "interior": float(nanmean(prof[(a >= INTERIOR[0]) & (a <= INTERIOR[1])])),
        }

    summary: dict = {
        "store": str(st.root),
        "fingerprint": st.fingerprint,
        "years": years,
        "reference_year": ref_year,
        "zone": args.zone,
        "n_edges": len(edges),
        "seed": args.seed,
        "model": str(args.model) if args.model else None,
        "edges": edges,
        "wall_s": time.time() - t0,
        "per_year": {},
    }
    for y in years:
        per_edge = []
        for r in results:
            s = adj_summary(r[(y, "edge")]["d"])
            s["control"] = float(nanmean(r[(y, "control")]["d"]))
            s["control_at_line"] = float(r[(y, "control")]["d"][k == 0][0])
            if pipe is not None:
                s.update({f"p_{kk}": v for kk, v in adj_summary(r[(y, "edge")]["dp"]).items()})
                s["p_control"] = float(nanmean(r[(y, "control")]["dp"]))
            for name in ("edge", "control"):
                for L, (cr, sa, pcr, psa) in r[(y, name)]["lag"].items():
                    s[f"lag{L}_{name}_cross"], s[f"lag{L}_{name}_same"] = cr, sa
                    s[f"lag{L}_{name}_p_cross"], s[f"lag{L}_{name}_p_same"] = pcr, psa
                if y != ref_year:
                    for kk, v in offset_summary(r[(y, name)]["ydiff"]).items():
                        s[f"ydiff_{name}_{kk}"] = v
            s["valid_share"] = r[(y, "edge")]["valid"]
            per_edge.append(s)
        agg = {key: float(nanmean(np.array([s[key] for s in per_edge]))) for key in per_edge[0]}
        agg["edge_ratio_median"] = float(
            np.nanmedian([s["edge"] / s["interior"] for s in per_edge])
        )
        agg["edge_ratio_per_edge"] = [round(s["edge"] / s["interior"], 3) for s in per_edge]
        if y != ref_year:
            agg["ydiff_edge_side_gap_per_edge"] = [
                round(abs(s["ydiff_edge_side_a"] - s["ydiff_edge_side_b"]), 4) for s in per_edge
            ]
            agg["ydiff_control_side_gap_per_edge"] = [
                round(abs(s["ydiff_control_side_a"] - s["ydiff_control_side_b"]), 4)
                for s in per_edge
            ]
        summary["per_year"][str(y)] = {"mean": agg, "per_edge": per_edge}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "a2_margin_check.json").write_text(json.dumps(summary, indent=1) + "\n")
    M = {y: summary["per_year"][str(y)]["mean"] for y in years}
    lines = [
        f"A2 inference-margin check: zone {args.zone}, {len(edges)} edge segments of {SEG} px "
        f"({sum(e['vertical'] for e in edges)} vertical), years {years}, seed {args.seed}; "
        f"control line {CONTROL} px into the first window",
        f"store {st.root} (fingerprint {st.fingerprint}), wall {summary['wall_s']:.0f} s",
        "1. adjacent-pixel cosine distance (mean over segments):",
        "  year  edge    near(1-8) interior  control(all) control(at line)  edge/int (median)",
    ]
    for y in years:
        m = M[y]
        lines.append(
            f"  {y}  {m['edge']:.4f}  {m['near']:.4f}    {m['interior']:.4f}    "
            f"{m['control']:.4f}       {m['control_at_line']:.4f}           "
            f"{m['edge_ratio_median']:.2f}"
        )
    if pipe is not None:
        lines.append(f"   probability |p(k) - p(k-1)| ({args.model.name}):")
        for y in years:
            m = M[y]
            lines.append(
                f"  {y}  {m['p_edge']:.4f}  {m['p_near']:.4f}    {m['p_interior']:.4f}    "
                f"{m['p_control']:.4f}"
            )
    lines.append(
        "2. lag test: cross d(-L,+L) - same-side d at lag 2L (excess), edge | control line"
    )
    lines.append("  year  " + "  ".join(f"L={L:<2} edge   ctrl " for L in LAGS))
    for y in years:
        m = M[y]
        cells = []
        for L in LAGS:
            ex_e = m[f"lag{L}_edge_cross"] - m[f"lag{L}_edge_same"]
            ex_c = m[f"lag{L}_control_cross"] - m[f"lag{L}_control_same"]
            cells.append(f"     {ex_e:+.4f} {ex_c:+.4f}")
        lines.append(f"  {y}" + "".join(cells))
    lines.append(
        "   cross / same at the edge: "
        + "; ".join(
            f"{y}: "
            + " ".join(
                f"{M[y][f'lag{L}_edge_cross'] / M[y][f'lag{L}_edge_same']:.2f}" for L in LAGS
            )
            for y in years
        )
    )
    if pipe is not None:
        lines.append("   probability excess |p(-L)-p(L)| - same side, edge:")
        for y in years:
            m = M[y]
            lines.append(
                f"  {y}  "
                + "  ".join(
                    f"L={L}: {m[f'lag{L}_edge_p_cross'] - m[f'lag{L}_edge_p_same']:+.4f}"
                    for L in LAGS
                )
            )
    lines.append(
        f"3. year difference: cosine distance Y vs {ref_year} by offset (edge strip | control)"
    )
    lines.append("  year  edge    near    interior side A  side B  |A-B| mean | control |A-B|")
    for y in years[1:]:
        m = M[y]
        gap_e = float(np.mean(m["ydiff_edge_side_gap_per_edge"]))
        gap_c = float(np.mean(m["ydiff_control_side_gap_per_edge"]))
        lines.append(
            f"  {y}  {m['ydiff_edge_edge']:.4f}  {m['ydiff_edge_near']:.4f}  "
            f"{m['ydiff_edge_interior']:.4f}   {m['ydiff_edge_side_a']:.4f}  "
            f"{m['ydiff_edge_side_b']:.4f}  {gap_e:.4f}     | {gap_c:.4f}"
        )
    lines.append("per-edge edge/interior ratio (embedding):")
    lines.extend(f"  {y}: {M[y]['edge_ratio_per_edge']}" for y in years)
    text = "\n".join(lines) + "\n"
    (args.out / "a2_margin_check.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
