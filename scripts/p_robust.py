"""Robustness of the paired product contrasts (review 2026-11-01), on rq1_eval runs that
hold the same units (rq1_eval --units-from with every product's run, e.g. data/results/S_*)
and dropped the same held-out classes (rq1_eval --drop-classes; checked per pair).

For every pair of the given runs, head, input and set (field sets, Ghana, COLD-CI), the
site AUROC difference (unit-mean probability, product a minus product b) under:

    all            the rq1_eval statistic, on its own draws (fingerprint checked)
    drop_top_cell  without the H3 cell that holds the most units of the set
    no_galamsey    without the galamsey (mining) units
    cell_balanced  every H3 cell weighs 1 in total (its units share that weight)

each with the percentile and the basic (reverse percentile) 95 % interval and a two-sided
bootstrap p-value, 2 min(P(d <= 0), P(d >= 0)). The subsets draw their own cells with the
same seed and number of draws. Holm is applied to the primary contrasts only (--holm-pairs; default every pair) (named in
the OlmoEarth v1.3 plan, A5: window XGB on the field sets, training window, "all");
every other row is descriptive.

With --distance (x5_distance.py units.parquet), the same "all" contrast per bin of the
distance from a held-out unit to the nearest training unit (km_to_all).

Writes <out>/robust_result.json and <out>/robust_summary.txt.

    uv run python scripts/p_robust.py --runs aef=data/results/S_aef tessera=data/results/S_tessera \\
        olmo=data/results/S_olmo --out data/results/P_robust
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import compass_eval as ce
import numpy as np
import pandas as pd
import rq1_eval
from p_aef_tessera import check_same_drop, check_same_share, unit_rows

SETS = ("field_sets", "ghana", "coldci")
INPUTS = ("window_2019-2021", "window_2023-2025")
PRIMARY = {"head": "xgb", "input": "window_2019-2021", "set": "field_sets", "variant": "all"}
BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, np.inf))


def _log(msg: str) -> None:
    print(msg, flush=True)


def auroc_reps(
    df: pd.DataFrame, draws: ce.Draws, balanced: bool = False
) -> tuple[float, np.ndarray]:
    """(point, replicates) of the unit-mean AUROC; balanced: each cell weighs 1."""
    cell = np.searchsorted(draws.cells, df["cell"].astype(str).to_numpy())
    if not np.array_equal(draws.cells[cell], df["cell"].astype(str).to_numpy()):
        raise SystemExit("unit cells missing from the draws")
    scale = np.ones(draws.cells.size)
    if balanced:
        scale = 1.0 / np.bincount(cell, minlength=draws.cells.size).clip(min=1)
    kw = {"score": df["mean_prob"].to_numpy(), "pred": None, "rank": True}
    kw |= {"y": df["y"].to_numpy().astype(np.int8), "cell": cell}
    point = ce.weighted_metrics(weights=scale[None, :], **kw)["auroc"][0]
    reps = ce.weighted_metrics(weights=draws.weights * scale[None, :], **kw)["auroc"]
    return float(point), np.asarray(reps, dtype=np.float64)


def contrast(a: pd.DataFrame, b: pd.DataFrame, draws: ce.Draws, balanced: bool = False) -> dict:
    pa, ra = auroc_reps(a, draws, balanced)
    pb, rb = auroc_reps(b, draws, balanced)
    d = ra - rb
    n_all = d.size
    d = d[np.isfinite(d)]
    point = pa - pb
    lo, hi = np.percentile(d, [2.5, 97.5])
    # (1 + count) / (B + 1): never exactly 0 when every replicate has the same sign
    tail = min(np.sum(d <= 0), np.sum(d >= 0))
    p = float(min(1.0, 2 * (1 + tail) / (d.size + 1)))
    return {
        "a": pa,
        "b": pb,
        "delta": point,
        "pct95": [float(lo), float(hi)],
        "basic95": [float(2 * point - hi), float(2 * point - lo)],
        "p_boot": p,
        "n_draws_nonfinite": int(n_all - d.size),
        "n_sites": len(a),
        "n_cells": int(draws.cells.size),
    }


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def pair_rows(
    ra: Path, rb: Path, config: str, inp: str, set_name: str, dist: pd.DataFrame | None
) -> dict[str, Any]:
    keys = rq1_eval.SETS[set_name][1]
    a, b = unit_rows(ra, config, inp, keys), unit_rows(rb, config, inp, keys)
    same = ["component", "unit_id", "y"]
    if len(a) != len(b) or not a[same].astype(str).equals(b[same].astype(str)):
        raise SystemExit(f"{config}/{inp}/{set_name}: unit sets differ ({len(a)} vs {len(b)})")
    # One cell per unit for both products, so the cell weights (bootstrap, cell-balanced,
    # drop_top_cell) are the same on both sides of the paired delta.
    if not a["cell"].astype(str).equals(b["cell"].astype(str)):
        raise SystemExit(f"{config}/{inp}/{set_name}: the products put units in other cells")
    doc = json.loads((ra / config / f"{inp}.json").read_text())["sets"][set_name]
    boot = doc["bootstrap"]
    cells_ab = pd.concat([a["cell"], b["cell"]]).astype(str)
    draws = ce.make_draws(cells_ab, boot["n_draws"], boot["seed"])
    if draws.fingerprint != boot["fingerprint"]:
        raise SystemExit(f"{config}/{inp}/{set_name}: draws differ from rq1_eval's")
    out: dict[str, Any] = {
        "all": contrast(a, b, draws),
        "cell_balanced": contrast(a, b, draws, True),
    }
    # The "all" points must be the rq1_eval site AUROCs of both runs.
    for side, run, pt in ((ra, ra, out["all"]["a"]), (rb, rb, out["all"]["b"])):
        ref = json.loads((run / config / f"{inp}.json").read_text())["sets"][set_name]
        want = ref["threshold_free"]["unit_mean"]["point"]["auroc"]
        if abs(pt - want) > 1e-9:
            raise SystemExit(f"{side} {config}/{inp}/{set_name}: AUROC {pt} != rq1_eval {want}")

    def subset(mask: np.ndarray, note: str) -> dict:
        sa, sb = a[mask].reset_index(drop=True), b[mask].reset_index(drop=True)
        if sa["y"].nunique() < 2:
            return {"skipped": f"one class left ({note})"}
        d = ce.make_draws(
            pd.concat([sa["cell"], sb["cell"]]).astype(str), boot["n_draws"], boot["seed"]
        )
        return contrast(sa, sb, d) | {"note": note}

    sizes = a["cell"].astype(str).value_counts()
    top = str(sizes.index[0])
    out["drop_top_cell"] = subset(
        (a["cell"].astype(str) != top).to_numpy(),
        f"cell {top}, {int(sizes.iloc[0])} of {len(a)} units",
    )
    gal = (a["cls"].astype(str) == "galamsey").to_numpy()
    out["no_galamsey"] = (
        subset(~gal, f"{int(gal.sum())} galamsey units")
        if gal.any()
        else {"skipped": "no galamsey units"}
    )
    if dist is not None:
        km = a.merge(dist, on=["component", "unit_id"], how="left")["km_to_all"].to_numpy()
        out["distance_bins"] = {
            f"{lo:g}-{hi:g} km": subset((km >= lo) & (km < hi), f"km_to_all in [{lo}, {hi})")
            for lo, hi in BINS
        }
        out["distance_bins"]["n_without_distance"] = int(np.isnan(km).sum())
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--runs", nargs="+", required=True, help="name=rq1_eval output folder, 2 or more"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--heads", default="xgb")
    ap.add_argument("--config-prefix", default="2019-2021")
    ap.add_argument("--distance", type=Path, default=None, help="x5_distance units.parquet")
    ap.add_argument(
        "--holm-pairs",
        default=None,
        help="comma list of a-b pairs in the Holm family (default: every pair of --runs; "
        "the plan's A5 family is the three AEF/TESSERA/OlmoEarth pairs)",
    )
    args = ap.parse_args(argv)
    runs = dict(r.split("=", 1) for r in args.runs)
    if len(runs) < 2:
        raise SystemExit("--runs: give at least two name=folder")
    dist = None
    if args.distance:
        dist = pd.read_parquet(args.distance, columns=["component", "unit_id", "km_to_all"])
        dist["unit_id"] = dist["unit_id"].astype(str)
    res: dict[str, Any] = {"runs": runs, "primary": PRIMARY, "pairs": {}}
    if args.distance:
        res["distance"] = {
            "path": str(args.distance),
            "sha256": rq1_eval.file_sha256(args.distance),
        }
    prim: list[tuple[str, float]] = []
    lines = ["Robustness of the paired site-AUROC contrasts (a - b); pct / basic 95 %, p_boot"]
    for (na, pa), (nb, pb) in itertools.combinations(runs.items(), 2):
        pair = f"{na}-{nb}"
        for head in args.heads.split(","):
            config = f"{args.config_prefix}_{head}"
            for inp in INPUTS:
                doc_a = json.loads((Path(pa) / config / f"{inp}.json").read_text())
                doc_b = json.loads((Path(pb) / config / f"{inp}.json").read_text())
                check_same_share(doc_a, doc_b, f"{pair} {config}/{inp}")
                check_same_drop(doc_a, doc_b, f"{pair} {config}/{inp}")
                for set_name in SETS:
                    if set_name not in doc_a["sets"] or set_name not in doc_b["sets"]:
                        continue
                    rows = pair_rows(Path(pa), Path(pb), config, inp, set_name, dist)
                    res["pairs"].setdefault(pair, {}).setdefault(head, {}).setdefault(inp, {})[
                        set_name
                    ] = rows
                    primary = (head, inp, set_name) == (
                        PRIMARY["head"],
                        PRIMARY["input"],
                        PRIMARY["set"],
                    )
                    if primary and (args.holm_pairs is None or pair in args.holm_pairs.split(",")):
                        prim.append((pair, rows["all"]["p_boot"]))
                    variants = {k: v for k, v in rows.items() if k != "distance_bins"}
                    variants |= {
                        f"dist {k}": v
                        for k, v in rows.get("distance_bins", {}).items()
                        if isinstance(v, dict)
                    }
                    for var, r in variants.items():
                        if "skipped" in r:
                            lines.append(
                                f"{pair:15s} {head:4s} {inp:17s} {set_name:10s} {var:18s} {r['skipped']}"
                            )
                            continue
                        lines.append(
                            f"{pair:15s} {head:4s} {inp:17s} {set_name:10s} {var:18s} "
                            f"d {r['delta']:+.4f} pct [{r['pct95'][0]:+.4f}, {r['pct95'][1]:+.4f}] "
                            f"basic [{r['basic95'][0]:+.4f}, {r['basic95'][1]:+.4f}] p {r['p_boot']:.3f} "
                            f"(n {r['n_sites']}, cells {r['n_cells']})"
                        )
            _log(f"  {pair} {head}: done")
    if prim:
        adj = holm([p for _, p in prim])
        res["holm_primary"] = {
            pair: {"p_boot": p, "p_holm": q} for (pair, p), q in zip(prim, adj, strict=True)
        }
        lines.append("Holm over the primary contrasts (xgb, window_2019-2021, field sets, all):")
        lines += [
            f"  {pair}: p {p:.3f} -> Holm {q:.3f}" for (pair, p), q in zip(prim, adj, strict=True)
        ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "robust_result.json").write_text(json.dumps(res, indent=1))
    (args.out / "robust_summary.txt").write_text("\n".join(lines) + "\n")
    _log("\n".join(lines[-6:]))
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
