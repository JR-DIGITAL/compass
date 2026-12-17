"""X5: distance from every held-out unit to the nearest training unit (experiments.yaml
rq3_transfer.X5; appendix table; feeds the field-set independence rule).

Unit centroids: training units from the label files by their unit id (COLD-CI polygons by
GeoPackage fid, Ghana farms and other-land-use points by OBJECT_ID, CSSVD plots by their
index in cc.load_cssvd, forest and WorldCover blocks by the centre of their 2 km block
key); held-out units of the five label components from the mean of their held-out pixel
coordinates (E4's heldout_pixel_coords.npz), held-out blocks from their block keys.
Distances are great-circle (haversine) nearest-neighbour distances in km, to three
training pools: all B1 training units ("all"), the Côte d'Ivoire subset and the Ghana
subset of scripts/x2_transfer.py (the rows of the RQ3 table), plus the nearest training
unit of the held-out unit's own source. Summaries per evaluation set and component:
median, quartiles, share within 1 km and 5 km.

Mining sites and other class drops: the training pool follows the run's own
--drop-train-classes (run_config drop_train_classes; aef_yearwindow_sweep.train_class_drop
on the cache's training rows, so a dropped class is no nearest neighbour), and
--drop-classes (as rq1_eval --drop-classes, e.g. galamsey) removes those held-out units
before the summaries. Per held-out unit the class is named as rq1_eval.pixel_classes does.

--run and --coords are required (the old B1 paths are in the help texts); --cache
defaults to the run_config's dataset_cache.

Writes <out>/x5_result.json and <out>/units.parquet.

    uv run python scripts/x5_distance.py --run RUN --coords E4_G/heldout_pixel_coords.npz \\
        --drop-classes galamsey --out data/results/X5_distance_G
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import rq1_eval  # noqa: E402
import x2_transfer as xt  # noqa: E402

# The old capped B1 coordinates, named in the help text only (--coords required)
COORDS = REPO / "data/results/E4_kalischek/heldout_pixel_coords.npz"
OUT = REPO / "data/results/X5_distance"
EARTH_KM = 6371.0088
_log = xt._log


def block_centres(ids: np.ndarray) -> np.ndarray:
    """(n, 2) lon/lat of 'source:blk_i_j' or 'source:cblk_i_j' keys."""
    out = np.empty((len(ids), 2), dtype=np.float64)
    for n, k in enumerate(np.asarray(ids, dtype=object).tolist()):
        _, i, j = k.split(":")[1].rsplit("_", 2)
        out[n] = ((int(i) + 0.5) * cc.BLOCK_DEG, (int(j) + 0.5) * cc.BLOCK_DEG)
    return out


def lonlat_centroids(gdf: gpd.GeoDataFrame) -> np.ndarray:
    c = cc.utm_centroid(gdf)
    if c.crs is None or c.crs.to_epsg() != 4326:
        c = c.to_crs(4326)
    return np.column_stack([c.x.to_numpy(), c.y.to_numpy()])


def training_centroids(
    units: np.ndarray, sources: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique training units with lon/lat centroids and source tags."""
    uniq, first = np.unique(units, return_index=True)
    usrc = sources[first]
    lonlat = np.full((len(uniq), 2), np.nan)
    keys = pd.Series(np.arange(len(uniq)), index=uniq)

    def fill(src: str, ids: np.ndarray, xy: np.ndarray) -> None:
        want = [f"{src}:{i}" for i in np.asarray(ids).tolist()]
        hit = keys.reindex(want)
        m = hit.notna().to_numpy()
        lonlat[hit[m].to_numpy().astype(int)] = xy[m]

    coldci = cc.load_coldci()
    fill("coldci", coldci["coldci_fid"].to_numpy(), lonlat_centroids(coldci))
    farms = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="cocoa_farms")
    fill(
        "ghana_farm",
        farms["OBJECT_ID"].to_numpy() if "OBJECT_ID" in farms.columns else farms.index.to_numpy(),
        lonlat_centroids(farms),
    )
    pts = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="other_land_uses").to_crs(4326)
    fill(
        "ghana_point",
        pts["OBJECT_ID"].to_numpy() if "OBJECT_ID" in pts.columns else pts.index.to_numpy(),
        np.column_stack([pts.geometry.x, pts.geometry.y]),
    )
    # Every plot row (dedupe=False): fill() looks the cache's unit ids up by row index, so a
    # superset serves v3 caches (all rows) and v4 caches (deduped subset, same index) alike
    cssvd = cc.load_cssvd(dedupe=False).to_crs(4326)
    fill("cssvd", cssvd.index.to_numpy(), np.column_stack([cssvd.geometry.x, cssvd.geometry.y]))
    for src in ("forest", "worldcover"):
        m = usrc == src
        lonlat[m] = block_centres(uniq[m])
    missing = np.isnan(lonlat[:, 0])
    if missing.any():
        by = dict(zip(*np.unique(usrc[missing], return_counts=True), strict=True))
        raise SystemExit(f"{int(missing.sum())} training units without a centroid: {by}")
    return uniq, usrc, lonlat


def heldout_centroids(cache: Path, coords: Path) -> pd.DataFrame:
    """One row per held-out unit: component, source, unit id, lon, lat."""
    z = np.load(coords, allow_pickle=True)
    rows = []
    for comp in rq1_eval.COMPONENTS:
        if f"{comp}_units" in z.files:
            u = z[f"{comp}_units"].astype(str)
            df = pd.DataFrame({"unit_id": u, "lon": z[f"{comp}_lon"], "lat": z[f"{comp}_lat"]})
            g = df.groupby("unit_id", sort=False)[["lon", "lat"]].mean().reset_index()
            g["component"] = comp
            rows.append(g)
    with np.load(cache, allow_pickle=True) as zc:
        for g in rows:  # the coordinates must be of this cache's held-out units
            if g.empty:
                continue
            comp = g["component"].iloc[0]
            held = np.unique(zc[f"{comp}_units"].astype(str)) if f"{comp}_units" in zc.files else []
            if not np.array_equal(np.sort(g["unit_id"].to_numpy().astype(str)), held):
                raise SystemExit(
                    f"{coords}: {comp} units differ from the cache {cache} (coordinates of "
                    "another run's cache?)"
                )
        for comp in ("forest_bg_holdout", "worldcover_bg_holdout"):
            if f"{comp}_units" in zc.files:
                u = np.unique(zc[f"{comp}_units"].astype(str))
                xy = block_centres(u)
                rows.append(
                    pd.DataFrame(
                        {"unit_id": u, "lon": xy[:, 0], "lat": xy[:, 1], "component": comp}
                    )
                )
    out = pd.concat(rows, ignore_index=True)
    out["source"] = out["unit_id"].str.split(":").str[0]
    return out


def heldout_classes(ho: pd.DataFrame, point_cls: dict[str, str]) -> np.ndarray:
    """Class per held-out unit row, named as rq1_eval.pixel_classes names pixels: 'cocoa'
    for the positive components, the Ghana point CLASS as cc.class_slug ('galamsey'),
    'background' for COLD-CI background, else the source tag ('forest', 'worldcover')."""
    out = []
    for comp, src, u in zip(ho["component"], ho["source"], ho["unit_id"], strict=True):
        if rq1_eval.COMPONENTS.get(comp) == 1:
            out.append("cocoa")
        elif src == "ghana_point":
            out.append(cc.class_slug(point_cls.get(u) or "ghana_point"))
        elif src == "coldci":
            out.append("background")
        else:
            out.append(str(src))
    return np.asarray(out, dtype=object)


def drop_heldout(ho: pd.DataFrame, classes: list[str]) -> tuple[pd.DataFrame, dict]:
    """Held-out unit rows without the classes in `classes` (column 'cls'); refuses a class
    no held-out unit has, as rq1_eval.drop_classes does."""
    if not classes:
        return ho, {}
    have = set(ho["cls"].astype(str))
    unknown = sorted(set(classes) - have)
    if unknown:
        raise SystemExit(f"--drop-classes: {unknown} not among the held-out classes {sorted(have)}")
    m = ho["cls"].astype(str).isin(classes).to_numpy()
    counts = {c: int((ho["cls"].astype(str) == c).sum()) for c in classes}
    return ho.loc[~m].reset_index(drop=True), counts


def training_rows(cache: Path, run_cfg: dict) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """Training units and sources of the cache, without the rows the run's own
    --drop-train-classes dropped (aef_yearwindow_sweep.train_class_drop)."""
    with np.load(cache, allow_pickle=True) as z:
        units, sources = z["units"], z["sources"]
        classes = run_cfg.get("drop_train_classes")
        if not classes:
            return units, sources, None
        import aef_yearwindow_sweep as sweep

        # cocoa rows come first in units/sources (the sweep's y_full); only the row count
        # of cocoa_stack is needed, read from its header, never the stack itself
        mm = cc.npz_member_memmap(cache, "cocoa_stack")
        if mm is None:
            raise SystemExit(f"{cache}: cocoa_stack is compressed; cannot count its rows cheaply")
        n_cocoa = len(mm)
        del mm
        attrs = {"unit_attrs_json": z["unit_attrs_json"]} if "unit_attrs_json" in z.files else {}
    if not 0 < n_cocoa <= len(units):
        raise SystemExit(f"{cache}: {n_cocoa} cocoa rows but {len(units)} training rows")
    y = np.zeros(len(units), dtype=np.int8)
    y[:n_cocoa] = 1
    keep, info = sweep.train_class_drop(y, units, sources, sweep.point_classes(attrs), classes)
    return units[keep], sources[keep], info


def nearest_km(query: np.ndarray, pool: np.ndarray) -> np.ndarray:
    if len(pool) == 0:
        return np.full(len(query), np.nan)
    tree = BallTree(np.radians(pool[:, [1, 0]]), metric="haversine")
    d, _ = tree.query(np.radians(query[:, [1, 0]]), k=1)
    return d[:, 0] * EARTH_KM


def summarise(d: np.ndarray) -> dict[str, float | int]:
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0}
    return {
        "n": int(d.size),
        "median_km": float(np.median(d)),
        "p25_km": float(np.percentile(d, 25)),
        "p75_km": float(np.percentile(d, 75)),
        "share_within_1km": float((d <= 1).mean()),
        "share_within_5km": float((d <= 5).mean()),
        "max_km": float(d.max()),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help=f"sweep run folder (old B1: {xt.RUN})")
    ap.add_argument(
        "--coords",
        type=Path,
        required=True,
        help=f"heldout_pixel_coords.npz of e4_kalischek_units.py on this cache (old B1: {COORDS})",
    )
    ap.add_argument("--cache", type=Path, default=None, help="default: run_config's dataset_cache")
    ap.add_argument(
        "--drop-classes",
        default=None,
        help="held-out classes left out of the summaries, as rq1_eval --drop-classes "
        "(e.g. galamsey)",
    )
    ap.add_argument("--out", type=Path, required=True, help=f"output folder (old B1: {OUT})")
    args = ap.parse_args(argv)
    args.drop_classes = rq1_eval.parse_drop_classes(args.drop_classes)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    cache = args.cache or cc.remap_path(run_cfg["dataset_cache"])
    units, sources, train_drop = training_rows(cache, run_cfg)
    if train_drop is not None:
        _log(f"training classes dropped as in the run: {train_drop['per_class']}")
    _log(f"{len(units):,} training rows")
    uniq, usrc, lonlat = training_centroids(units, sources)
    _log(f"{len(uniq):,} training units with centroids")
    country, block_counts = xt.row_country(uniq, usrc)
    pools = {"all": np.ones(len(uniq), bool), "civ": country == "civ", "ghana": country == "ghana"}

    ho = heldout_centroids(cache, args.coords)
    with np.load(cache, allow_pickle=True) as z:
        attrs = {"unit_attrs_json": z["unit_attrs_json"]} if "unit_attrs_json" in z.files else {}
    import aef_yearwindow_sweep as sweep

    ho["cls"] = heldout_classes(ho, sweep.point_classes(attrs))
    ho, held_drop = drop_heldout(ho, args.drop_classes)
    if held_drop:
        _log(f"held-out units dropped: {held_drop}")
    q = ho[["lon", "lat"]].to_numpy()
    for name, m in pools.items():
        ho[f"km_to_{name}"] = nearest_km(q, lonlat[m])
    same = np.full(len(ho), np.nan)
    for src in ho["source"].unique():
        hm = (ho["source"] == src).to_numpy()
        same[hm] = nearest_km(q[hm], lonlat[usrc == src])
    ho["km_to_same_source"] = same
    # A 2 km block that straddles a held-out cell edge has training pixels outside the cell
    # and held-out pixels inside under one block key; both sides sit at the block centre here,
    # so such held-out blocks get distance zero although the pixels are disjoint.
    training_keys = set(uniq.tolist())
    ho["block_key_in_training"] = ho["unit_id"].isin(training_keys) & ho["component"].isin(
        ["forest_bg_holdout", "worldcover_bg_holdout"]
    )
    shared = {
        comp: int(ho.loc[ho["component"] == comp, "block_key_in_training"].sum())
        for comp in ("forest_bg_holdout", "worldcover_bg_holdout")
    }
    result: dict[str, Any] = {
        "heldout_block_keys_in_training": {**shared, "total": sum(shared.values())},
        "git_hash": xt._git_hash(),
        "cache": str(cache),
        "coords": str(args.coords),
        "run": str(args.run),
        "train_class_drop": train_drop,
        "drop_classes": args.drop_classes or None,
        "heldout_units_dropped": held_drop or None,
        "n_training_units": len(uniq),
        "training_units_by_source": {
            k: int(v) for k, v in zip(*np.unique(usrc, return_counts=True), strict=True)
        },
        "training_units_by_country": {
            k: int(v) for k, v in zip(*np.unique(country, return_counts=True), strict=True)
        },
        "block_country_counts": block_counts,
        "n_heldout_units": len(ho),
        "by_set": {},
        "by_component": {},
    }
    cols = [f"km_to_{n}" for n in pools] + ["km_to_same_source"]
    for sname, (_, keys) in rq1_eval.SETS.items():
        m = ho["component"].isin(keys).to_numpy()
        result["by_set"][sname] = {c: summarise(ho.loc[m, c].to_numpy()) for c in cols}
    for comp in rq1_eval.COMPONENTS:
        m = (ho["component"] == comp).to_numpy()
        if m.any():
            result["by_component"][comp] = {c: summarise(ho.loc[m, c].to_numpy()) for c in cols}
    result["elapsed_s"] = time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    ho.to_parquet(args.out / "units.parquet", index=False)
    (args.out / "x5_result.json").write_text(json.dumps(result, indent=1))
    for sname, blk in result["by_set"].items():
        print(
            f"{sname:12s} "
            + "  ".join(
                f"{c.removeprefix('km_to_')}: med {v.get('median_km', float('nan')):.2f} km, <1 km {100 * v.get('share_within_1km', 0):.0f}%"
                for c, v in blk.items()
            )
        )
    _log(f"wrote {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
