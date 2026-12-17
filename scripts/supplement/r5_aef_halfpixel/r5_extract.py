"""R5: re-extract the AEF held-out pixels of the field sets (Ghana farms, Ghana other-land-use
points, CSSVD plots) with the extraction code of the v2 cache build (aef_yearwindow_sweep.py
_build_wide_dataset_locked, held-out calls), reading the AEF tiles with either their declared
transforms ("declared", = the v2 cache) or the corrected transforms ("corrected", VRTs from
make_vrts.py). No repo file is edited; the GeoTIFFs are only read.
Usage: r5_extract.py <declared|corrected> <vrt_dir> <holdout_cells.json> <out.npz>"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import aef_classifier as aef  # noqa: E402
import compass_common as cc  # noqa: E402
import compass_embeddings as ce  # noqa: E402

YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
HOLDOUT_FRAC = 0.2


def corrected_reader(vrt_dir: Path, tiles: list[str]) -> ce.AefReader:
    paths = {yr: cc.aef_path(yr) for yr in YEARS}
    srcs = {yr: rasterio.open(p) for yr, p in paths.items()}  # default file, unused (every call routes)
    tile_srcs = {yr: {} for yr in YEARS}
    for yr in YEARS:
        for t in tiles:
            v = vrt_dir / f"aef_{t}_{yr}.vrt"
            if v.exists():
                tile_srcs[yr][t] = rasterio.open(v)
    return ce.AefReader(YEARS, srcs=srcs, tile_srcs=tile_srcs, paths=paths, owns=True)


def main() -> None:
    mode, vrt_dir, cells_path, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    aef.DEDUPE_TILES = True  # as the build (--dedupe-tiles)
    tiles = cc.distinct_aef_tiles(aef.AEF_TILES)
    cells, _doc, sha = cc.read_holdout_cells(cells_path, aef.GHANA_HOLDOUT_H3_RESOLUTION)
    assert sha.startswith("2d5bf9ba"), sha
    if mode == "declared":
        reader = ce.open_reader("aef", YEARS, tiles=tiles)
    elif mode == "corrected":
        reader = corrected_reader(vrt_dir, tiles)
    else:
        raise SystemExit(mode)
    res = {}
    attrs = []
    with reader:
        cssvd = cc.load_cssvd(log_note=" after filter")
        m: dict = {}
        X, g, xs, ys = aef.extract_cssvd_multiyear(
            cssvd, reader, holdout=True, holdout_frac=HOLDOUT_FRAC, holdout_tile_ids=cells,
            ring_buffer=None, group_by="tile", meta_out=m)
        res["cssvd_cocoa_holdout"] = (X, g, m["units"], m["sources"], xs, ys)
        m = {}
        X, g, xs, ys = aef.extract_ghana_cocoa_multiyear(
            reader, holdout=True, holdout_frac=HOLDOUT_FRAC, holdout_tile_ids=cells,
            ring_buffer=None, meta_out=m)
        res["ghana_cocoa_holdout"] = (X, g, m["units"], m["sources"], xs, ys)
        attrs += m["attrs"]
        m = {}
        X, g, xs, ys = aef.extract_ghana_background_multiyear(
            reader, holdout=True, holdout_frac=HOLDOUT_FRAC, holdout_tile_ids=cells,
            ring_buffer=None, meta_out=m)
        res["ghana_bg_holdout"] = (X, g, m["units"], m["sources"], xs, ys)
        attrs += m["attrs"]
        cov = reader.coverage_stats.to_dict()
    arrays = {}
    for k, (X, g, u, s, xs, ys) in res.items():
        arrays[k] = np.asarray(X, dtype=np.float32)
        arrays[f"{k}_groups"] = np.asarray(g).astype(str)
        arrays[f"{k}_units"] = np.asarray(u).astype(str)
        arrays[f"{k}_sources"] = np.asarray(s).astype(str)
        arrays[f"{k}_xs"] = np.asarray(xs, dtype=np.float64)
        arrays[f"{k}_ys"] = np.asarray(ys, dtype=np.float64)
        print(k, X.shape, len(set(np.asarray(u).tolist())), "units", flush=True)
    arrays["unit_attrs_json"] = np.array(json.dumps(attrs, default=str))
    arrays["coverage_stats_json"] = np.array(json.dumps(cov))
    arrays["mode"] = np.array(mode)
    np.savez(out, **arrays)
    print("wrote", out)


if __name__ == "__main__":
    main()
