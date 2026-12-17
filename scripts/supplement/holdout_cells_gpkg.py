"""GeoPackage of the H3 cells (resolution 6) of the paper's spatial split: the 405 held-out cells and the
cells that hold training rows, with counts per cell.

Held-out cells come from holdout_cells.json (sha256 2d5bf9ba..., tag `cellsd7e43cac` in the cache name,
seed 0, 20% of 2,098 labelled cells; data_paths key holdout_cells, shipped in data/).
Training cells and row counts per source come from the `groups` and `sources` arrays of the AEF v4
cache (rows before the galamsey drop; --cache). Held-out test sites per cell come from the GS units of
the AEF 2019-2021 XGBoost model scored on the 2023-2025 window (<results_root>/G_aef). CAPRESSA walks per
cell come from the walked CAPRESSA plot outlines (--walks, layer farms; partner data, not shared).

Layers: holdout_cells, training_cells (polygons, EPSG:4326), readme.
Usage: uv run python scripts/supplement/holdout_cells_gpkg.py --walks <CAPRESSA walks gpkg> [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
CELLS = cc.HOLDOUT_CELLS_JSON
CELLS_SHA = "2d5bf9bab1e7275db61bdb7b79b486a83cc31dce88c23f0c5097408b3aa01251"
CACHE_NAME = (
    "bin_yrwindow_years2019-2020-2021-2022-2023-2024-2025_hf0.2_forty2020_cwbalanced_"
    "regionall_cbgmin0.25_cssvdho_seed0_h3grp_xbuf100_exdp_mapho_cellsd7e43cac_dedup_v4_cpolyall_cpx3000_"
    "nf1000000_nw1000000_scheme582e4b33.npz"
)
CACHE = (
    Path(cc.DATASET_CACHE_ROOT) / "aef" / CACHE_NAME
    if cc.DATASET_CACHE_ROOT is not None
    else cc.AEF_OUT_ROOT / "_dataset_cache" / CACHE_NAME
)
UNITS = cc.RESULTS_ROOT / "G_aef/units_2019-2021_xgb_window_2023-2025.parquet"
COUNTRIES = cc.COUNTRY_BOUNDARY_GPKG
OUT = cc.RESULTS_ROOT / "HOLDOUT_cells" / "compass_holdout_cells_h3r6.gpkg"


UTM = "EPSG:32630"


def file_info(path: Path, hash_content: bool = True) -> str:
    st = path.stat()
    mtime = datetime.fromtimestamp(st.st_mtime, UTC).strftime("%Y-%m-%d %H:%M UTC")
    md5 = f"md5 {hashlib.md5(path.read_bytes()).hexdigest()}, " if hash_content else ""
    return f"{path} ({md5}{st.st_size} bytes, modified {mtime})"


def cell_poly(c: str) -> Polygon:
    return Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--walks", type=Path, required=True, help="CAPRESSA walks GeoPackage (partner data)"
    )
    ap.add_argument("--cache", type=Path, default=CACHE, help="AEF v4 dataset cache")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    raw = CELLS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CELLS_SHA:
        raise SystemExit(f"{CELLS}: sha256 differs from the paper's held-out cells")
    doc = json.loads(raw)
    held = sorted(doc["cells"])

    z = np.load(a.cache, allow_pickle=True)
    if sorted(map(str, z["holdout_cell_ids"])) != held:
        raise SystemExit("cache holdout_cell_ids differ from holdout_cells.json")
    tr = pd.DataFrame(
        {"cell": pd.Series(z["groups"]).str.removeprefix("h3_"), "source": z["sources"]}
    )
    tr_counts = (
        tr.groupby(["cell", "source"]).size().unstack(fill_value=0).add_prefix("train_rows_")
    )
    tr_counts["train_rows"] = tr_counts.sum(axis=1)
    overlap = sorted(set(held) & set(tr_counts.index))

    u = pd.read_parquet(UNITS, columns=["component", "unit_id", "cell"])
    te = u.drop_duplicates("unit_id").groupby(["cell", "component"]).size().unstack(fill_value=0)
    te.columns = [f"test_sites_{c.replace('_holdout', '')}" for c in te.columns]
    te["test_sites"] = te.sum(axis=1)

    w = gpd.read_file(a.walks, layer="farms")
    c = w.geometry.representative_point()
    w["cell"] = [h3.latlng_to_cell(y, x, 6) for x, y in zip(c.x, c.y, strict=True)]
    # one outline per farm; a farm counts in a year bin if any of its (non-duplicate) walks falls in it
    nd = w[~w.is_duplicate]
    years = nd.groupby("farm_id").walk_year.agg(lambda x: set(x.dropna().astype(int)))
    wl = w[w.farm_outline].copy()
    wl["y1921"] = wl.farm_id.map(lambda f: any(2019 <= y <= 2021 for y in years.get(f, ())))
    wl["y2223"] = wl.farm_id.map(lambda f: any(2022 <= y <= 2023 for y in years.get(f, ())))
    wc = (
        pd.DataFrame(
            {
                "capressa_farms": wl.groupby("cell").size(),
                "capressa_farms_walked_2019_2021": wl[wl.y1921].groupby("cell").size(),
                "capressa_farms_walked_2022_2023": wl[wl.y2223].groupby("cell").size(),
            }
        )
        .fillna(0)
        .astype(int)
    )

    countries = pd.concat(
        [gpd.read_file(COUNTRIES, layer=lyr).to_crs(4326) for lyr in ("civ", "gha")],
        ignore_index=True,
    )
    name_col = next(
        (
            col
            for col in countries.columns
            if col.lower() in ("name", "admin", "country", "name_en", "iso_a3")
        ),
        None,
    )

    def layer(cells: list[str], role: str) -> gpd.GeoDataFrame:
        g = gpd.GeoDataFrame(
            {"cell": cells, "role": role}, geometry=[cell_poly(x) for x in cells], crs=4326
        )
        if name_col:  # country with the largest share of the hexagon
            gu, cu = g.to_crs(UTM), countries[[name_col, "geometry"]].to_crs(UTM)
            ov = gpd.overlay(gu.reset_index()[["index", "geometry"]], cu, how="intersection")
            ov["a"] = ov.area
            best = ov.sort_values("a").groupby("index")[name_col].last()
            g["country"] = best.reindex(g.index).values
        # farms whose outline touches the cell, wherever their representative point lies
        touch = gpd.sjoin(
            wl[["farm_id", "geometry"]], g[["cell", "geometry"]], predicate="intersects"
        )
        g = g.join(
            touch.groupby("cell").farm_id.nunique().rename("capressa_farms_touching"), on="cell"
        )
        g = g.join(tr_counts, on="cell").join(te, on="cell").join(wc, on="cell")
        num = g.columns.difference(["cell", "role", "country", "geometry"])
        g[num] = g[num].fillna(0).astype(int)
        return g

    hold = layer(held, "held_out")
    train = layer(sorted(set(tr_counts.index) - set(held)), "training")
    git = lambda *x: subprocess.run(  # noqa: E731
        ["git", *x], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    build_info_sha = hashlib.sha256(str(z["build_info_json"]).encode()).hexdigest()
    rows = [
        (
            "role",
            "held_out: cells of the paper's test sets (no training row); training: cells that hold training rows "
            "(the labelled cells of the split plus the cells of the sampled forest and WorldCover background rows)",
        ),
        ("cell", "H3 cell id, resolution 6 (about 36 km2)"),
        (
            "country",
            f"country with the largest share of the hexagon, empty if it overlaps neither ({COUNTRIES.name})",
        ),
        (
            "train_rows_*",
            "training pixels (rows) per source in the AEF v4 cache, before the galamsey drop",
        ),
        (
            "test_sites_*",
            "held-out test sites per component (GS units of the AEF 2019-2021 XGBoost scored on 2023-2025; "
            "the set of test sites is the same in every window)",
        ),
        (
            "capressa_farms*",
            "CAPRESSA farms (one outline per farm: farm_outline) whose representative point lies in the "
            "cell; the year bins count a farm if any of its walks falls in them",
        ),
        (
            "capressa_farms_touching",
            "CAPRESSA farms whose outline touches the cell; above capressa_farms when farms straddle a cell "
            "boundary (exclude these when picking spatial test farms in held-out cells)",
        ),
        (
            "held_out_cells_file",
            f"{CELLS} (sha256 {CELLS_SHA[:16]}, seed {doc['params'].get('seed')}, "
            f"{doc['n_cells']} of {doc['params']['diagnostics']['n_tiles_combined']} labelled cells)",
        ),
        (
            "cache",
            f"{file_info(a.cache, hash_content=False)}; build_info sha256 {build_info_sha[:16]}",
        ),
        ("units", file_info(UNITS)),
        ("walks", file_info(a.walks)),
        ("held_out_cells_with_training_rows", str(len(overlap))),
        (
            "script",
            "scripts/supplement/holdout_cells_gpkg.py (compass repo, sha256 "
            f"{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]})",
        ),
        ("commit", f"{git('rev-parse', 'HEAD')} ({git('describe', '--always', '--dirty')})"),
        ("created", datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")),
        (
            "use",
            "test new field data only in held_out cells; sites in training cells are not a spatial test",
        ),
    ]
    readme = gpd.GeoDataFrame(pd.DataFrame(rows, columns=["item", "description"]), geometry=None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    hold.to_file(a.out, layer="holdout_cells", driver="GPKG")
    train.to_file(a.out, layer="training_cells", driver="GPKG")
    readme.to_file(a.out, layer="readme", driver="GPKG")
    print(
        f"{a.out}: held-out {len(hold)} cells ({hold.test_sites.sum()} test sites, {hold.capressa_farms.sum()} CAPRESSA farms), "
        f"training {len(train)} cells; held-out cells with training rows: {len(overlap)}"
    )
    print(hold.groupby("country", dropna=False).size().to_dict() if "country" in hold else "")


if __name__ == "__main__":
    main()
