"""Site AUROC inside and outside a strip around the UTM zone boundaries (AEF mosaic seams).

The AEF GeoZarr mosaic averages the int8 values of neighbouring UTM files where they overlap.
This check splits the common test sites of the GS runs (XGBoost trained 2019-2021) into those
within UTM_STRIP_HALF degrees of longitude of a zone boundary (-6, 0) and the rest, and reports
per set and window the site AUROC (unit mean probability) of each product, the paired
differences AEF minus TESSERA and AEF minus OlmoEarth, and the difference of each paired
difference between inside and outside. If the averaging hurt AEF, AEF minus the other products
would be lower inside the strip.

Bootstrap: the draws of the paper (compass_eval.make_draws over the set's H3 cells, 2000 draws,
seed 0, fingerprint checked against the run JSON); each subgroup is scored with the same draw
weights, so inside, outside and their contrast are paired.

Sources: paper_srs/results_v2_sources.yaml (root, main.gs, aef_only.x5), the same strip
constants as scripts/paper_tables_v2.py (macros rqSetupUtmStrip*).

Usage:
    uv run python scripts/supplement/utm_strip_check.py [--out DIR]
Writes DIR/utm_strip_check.json (default <root>/UTM_strip).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_eval as ce
import numpy as np
import pandas as pd
import yaml
from paper_tables_v2 import UTM_BOUNDARIES, UTM_STRIP_HALF

REPO = Path(__file__).resolve().parents[2]
SOURCES = REPO / "paper_srs" / "results_v2_sources.yaml"
PRODUCTS = ("aef", "tessera", "olmo")
SETS = ("field_sets", "coldci")
WINDOWS = ("2019-2021", "2023-2025")
CONFIG = "2019-2021_xgb"


def num(x: float) -> float | None:
    """JSON-safe float (NaN -> null)."""
    return None if not np.isfinite(x) else float(x)


def ci(a: np.ndarray) -> list[float | None]:
    if np.isnan(a).all():
        return [None, None]
    lo, hi = np.nanpercentile(a, [2.5, 97.5])
    return [num(lo), num(hi)]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    src = yaml.safe_load(SOURCES.read_text())
    root = Path(src["root"])
    gs = {p: root / src["main"]["gs"][p] for p in PRODUCTS}
    x5 = root / src["aef_only"]["x5"] / "units.parquet"
    xy = pd.read_parquet(x5, columns=["component", "unit_id", "lon"])
    if xy.duplicated(["component", "unit_id"]).any():
        raise SystemExit(f"{x5}: duplicate (component, unit_id)")

    out: dict = {
        "strip_half_width_deg": UTM_STRIP_HALF,
        "boundaries_lon": list(UTM_BOUNDARIES),
        "config": CONFIG,
        "metric": "site AUROC (threshold_free unit_mean), XGBoost trained 2019-2021",
        "sources": {p: str(d) for p, d in gs.items()} | {"x5": str(x5)},
        "x5_sha256": sha256(x5),
        "git": subprocess.run(
            ["git", "-C", str(REPO), "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "results": {},
    }
    for win in WINDOWS:
        tabs, js = {}, {}
        for p in PRODUCTS:
            tabs[p] = pd.read_parquet(gs[p] / f"units_{CONFIG}_window_{win}.parquet")
            js[p] = json.loads((gs[p] / CONFIG / f"window_{win}.json").read_text())
        for s in SETS:
            comps = js["aef"]["sets"][s]["components"]
            fp = js["aef"]["sets"][s]["bootstrap"]["fingerprint"]
            u = {}
            for p in PRODUCTS:
                if js[p]["sets"][s]["components"] != comps:
                    raise SystemExit(f"{p} {win} {s}: components differ from AEF")
                t = tabs[p][tabs[p]["component"].isin(comps)]
                u[p] = t.set_index(["component", "unit_id"]).sort_index()
            idx = u["aef"].index
            for p in PRODUCTS:
                if not u[p].index.equals(idx):
                    raise SystemExit(f"{p} {win} {s}: units differ from AEF (not common sites)")
                if not (u[p]["y"].to_numpy() == u["aef"]["y"].to_numpy()).all():
                    raise SystemExit(f"{p} {win} {s}: labels differ")
                if not (u[p]["cell"].to_numpy() == u["aef"]["cell"].to_numpy()).all():
                    raise SystemExit(f"{p} {win} {s}: cells differ")
            base = u["aef"].reset_index()
            lon = base.merge(xy, on=["component", "unit_id"], how="left")["lon"].to_numpy()
            if np.isnan(lon).any():
                raise SystemExit(f"{win} {s}: {int(np.isnan(lon).sum())} sites without lon")
            dist = np.min(np.abs(lon[:, None] - np.asarray(UTM_BOUNDARIES)[None, :]), axis=1)
            inside = dist <= UTM_STRIP_HALF
            y = base["y"].to_numpy()
            cells = base["cell"].astype(str).to_numpy()
            draws = ce.make_draws(cells, 2000, 0)
            if draws.fingerprint != fp:
                raise SystemExit(f"{win} {s}: draws fingerprint {draws.fingerprint} != run {fp}")
            cidx = np.searchsorted(draws.cells, cells)
            W = draws.weights
            ones = np.ones((1, W.shape[1]), dtype=W.dtype)

            def auc(
                score: np.ndarray, mask: np.ndarray, w: np.ndarray, y=y, cidx=cidx
            ) -> np.ndarray:
                r = ce.weighted_metrics(score[mask], None, y[mask], cidx[mask], w)
                return np.asarray(r["auroc"], dtype=float)

            # full-set point must reproduce the run JSON
            full: dict = {}
            for p in PRODUCTS:
                pt = float(auc(u[p]["mean_prob"].to_numpy(), np.ones_like(inside), ones)[0])
                ref = js[p]["sets"][s]["threshold_free"]["unit_mean"]["point"]["auroc"]
                if abs(pt - ref) > 1e-9:
                    raise SystemExit(f"{p} {win} {s}: site AUROC {pt} != run {ref}")
                full[p] = pt
            near = np.argmin(np.abs(lon[:, None] - np.asarray(UTM_BOUNDARIES)[None, :]), axis=1)
            blk: dict = {
                "draws_fingerprint": draws.fingerprint,
                "full_set_site_auroc": full,
                "outside_lon_range": [float(lon[~inside].min()), float(lon[~inside].max())],
                "outside_n_west_east_of_inside": [
                    int((lon[~inside] < UTM_BOUNDARIES[0]).sum()),
                    int((lon[~inside] > UTM_BOUNDARIES[0]).sum()),
                ],
            }
            reps: dict = {}
            for g, mask in (("inside", inside), ("outside", ~inside)):
                gb: dict = {
                    "n_sites": int(mask.sum()),
                    "n_cocoa": int((y[mask] == 1).sum()),
                    "n_background": int((y[mask] == 0).sum()),
                    "n_cells": int(np.unique(cells[mask]).size),
                    "n_sites_by_nearest_boundary": {
                        f"{b:g}": int((mask & (near == i)).sum())
                        for i, b in enumerate(UTM_BOUNDARIES)
                    },
                }
                r, pt = {}, {}
                for p in PRODUCTS:
                    sc = u[p]["mean_prob"].to_numpy()
                    r[p], pt[p] = auc(sc, mask, W), float(auc(sc, mask, ones)[0])
                    gb[p] = {"point": num(pt[p]), "ci95": ci(r[p])}
                for q in ("tessera", "olmo"):
                    d = r["aef"] - r[q]
                    gb[f"aef_minus_{q}"] = {"point": num(pt["aef"] - pt[q]), "ci95": ci(d)}
                    reps[(g, q)] = (d, pt["aef"] - pt[q])
                blk[g] = gb
            for q in ("tessera", "olmo"):
                di, pi = reps[("inside", q)]
                do, po = reps[("outside", q)]
                blk[f"aef_minus_{q}_inside_minus_outside"] = {
                    "point": num(pi - po),
                    "ci95": ci(di - do),
                }
            out["results"].setdefault(win, {})[s] = blk

    dst = args.out or root / "UTM_strip"
    dst.mkdir(parents=True, exist_ok=True)
    f = dst / "utm_strip_check.json"
    f.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(f)

    def fv(x: float | None, sign: str = "") -> str:
        return "n/a" if x is None else f"{x:{sign}.3f}"

    for win, sets in out["results"].items():
        for s, b in sets.items():
            print(f"\n{win} {s}")
            for g in ("inside", "outside"):
                gb = b[g]
                print(
                    f"  {g:7s} n={gb['n_sites']:5d} ({gb['n_cocoa']}/{gb['n_background']}, "
                    f"{gb['n_cells']} cells)  "
                    + "  ".join(f"{p} {fv(gb[p]['point'])}" for p in PRODUCTS)
                    + "  "
                    + "  ".join(
                        f"aef-{q} {fv(gb[f'aef_minus_{q}']['point'], '+')} "
                        f"{gb[f'aef_minus_{q}']['ci95']}"
                        for q in ("tessera", "olmo")
                    )
                )
            for q in ("tessera", "olmo"):
                k = f"aef_minus_{q}_inside_minus_outside"
                print(f"  {k}: {fv(b[k]['point'], '+')} {b[k]['ci95']}")


if __name__ == "__main__":
    main()
