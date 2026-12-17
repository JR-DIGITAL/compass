"""Gate 2, per tile from the C2 maps: our 2019-2021 window map against the Kalischek 2023
map on every distinct AEF tile (spec rq1_temporal.gates_before_text, second item).

Reads prob_<tile>.tif of the window_2019-2021 map job (uint8 floor(100 p), 255 nodata) and
kalischek_prob_<tile>_uint8.tif (uint8 rint(100 p), 255 nodata) on the same grid, and
counts, per tile, pixels inside Côte d'Ivoire or Ghana (Natural Earth admin-0, the mask of
scripts/aoi_sample.py) that both maps cover:

    * our share at the map's t* on the 0.01 grid and at the matched-area threshold (both
      0.43 for this window, read from the job manifest),
    * the Kalischek share at 0.65 and at its matched-area threshold (0.32, read from
      data/results/E4_kalischek/e4_result.json operating_points), where "at 0.65" means
      tile value >= 65, i.e. rint(100 p) >= 65, as in the AOI-sample check,
    * the cross-tab both / ours only / Kalischek only / neither at both Kalischek points.

Two pixel sets per tile: "tile" is every in-country pixel of the tile (a map property; the
MGRS tiles overlap, so these do not add up over the AOI) and "aoi" keeps only the pixels
the tile owns under the first-match partition of scripts/aoi_sample.py, so the AOI totals
count every pixel once and are comparable with the AOI sample's shares. The AOI totals
are also split by country. The duplicate tile 29PQJ is skipped (cc.distinct_aef_tiles).

Writes <out>/per_tile.json, <out>/summary.json and <out>/per_tile.md.

    uv run python scripts/t1_kalischek_tiles.py [--maps data/maps/window_2019-2021]
        [--out data/results/T1_kalischek_tiles] [--tiles 30NVN,...] [--workers 4]

--second-maps adds a second map job of the same input on the same grids (the TESSERA
maps, data/maps_tessera/<job>; label --second-label, default "tessera"). Every pixel set
then also requires a value in the second map, so all three maps are compared on the same
pixels, and the summaries add the second map's share at its own t* and matched-area
threshold (from its manifest), the cross-tab first vs second map at t* and at the
matched-area thresholds, and the second map vs Kalischek at 0.65 and at matched area.
Per tile and in total it also counts the pixels of each set that the second map leaves
out (first map and Kalischek valid, second map nodata). Without the option the outputs
are the ones above, unchanged.

    uv run python scripts/t1_kalischek_tiles.py --maps data/maps/window_2023-2025 \
        --second-maps data/maps_tessera/window_2023-2025 \
        --out data/results/T1_tessera_tiles/window_2023-2025
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402

# Kalischek et al. 2023 probability map cut to the AEF tile grids (kalischek_to_tiles.py)
KDIR = cc.DATA_PATHS.get("kalischek_tiles_dir", REPO / "data/auxiliary/kalischek_tiles")
MAPS = cc.MAPS_ROOT / "window_2019-2021"
E4 = cc.RESULTS_ROOT / "E4_kalischek/e4_result.json"
OUT = cc.RESULTS_ROOT / "T1_kalischek_tiles"
NODATA = 255
COUNTRIES = ("civ", "gha")
KAL_POINTS = ("kalischek_065", "matched_area")


def _log(msg: str) -> None:
    print(msg, flush=True)


def thresholds_on_grid(manifest: dict, e4: dict, second: dict | None = None) -> dict[str, int]:
    """Integer map values v such that value >= v is the operating point; with the
    manifest of a second map job, also its own t* and matched-area threshold."""
    kal = e4["operating_points"]["kalischek"]
    thr = {
        "ours_t_star": round(manifest["t_star_on_map_grid"] * 100),
        "ours_matched": round(manifest["t_matched"] * 100),
        "kalischek_065": round(kal["kalischek_065"] * 100),
        "kalischek_matched": round(kal["matched_area"] * 100),
    }
    if second is not None:
        thr["second_t_star"] = round(second["t_star_on_map_grid"] * 100)
        thr["second_matched"] = round(second["t_matched"] * 100)
    return thr


def owner_mask(
    tile: str,
    shape: tuple[int, int],
    transform,
    bounds: dict[str, tuple[float, float, float, float]],
) -> np.ndarray:
    """True where `tile` is the first AEF_TILES entry whose box holds the pixel centre
    (the partition of scripts/aoi_sample.owner_tiles, here on the full grid). Separable:
    lon depends on the column only, lat on the row only."""
    h, w = shape
    lon = transform.c + (np.arange(w) + 0.5) * transform.a
    lat = transform.f + (np.arange(h) + 0.5) * transform.e
    canon = str(cc.canonical_aef_tiles(np.array([tile], dtype=object))[0])
    taken = np.zeros(shape, dtype=bool)
    mine = np.zeros(shape, dtype=bool)
    for tile_id, (left, bottom, right, top) in bounds.items():
        rows = (lat >= bottom) & (lat <= top)
        cols = (lon >= left) & (lon <= right)
        if not rows.any() or not cols.any():
            continue
        inside = np.outer(rows, cols) & ~taken
        this = str(cc.canonical_aef_tiles(np.array([tile_id], dtype=object))[0])
        if this == canon:
            mine |= inside
        taken |= inside
    return mine


def tile_stats(
    tile: str,
    maps: Path,
    thr: dict[str, int],
    bounds: dict[str, tuple[float, float, float, float]],
    second_maps: Path | None = None,
) -> dict:
    t0 = time.time()
    with rasterio.open(maps / f"prob_{tile}.tif") as src:
        ours = src.read(1)
        shape, tr = ours.shape, src.transform
    with rasterio.open(KDIR / f"kalischek_prob_{tile}_uint8.tif") as src:
        if src.shape != shape or src.transform != tr:
            raise SystemExit(f"{tile}: Kalischek tile grid differs from the map grid")
        kal = src.read(1)
    valid = (ours != NODATA) & (kal != NODATA)
    second = None
    if second_maps is not None:
        with rasterio.open(second_maps / f"prob_{tile}.tif") as src:
            if src.shape != shape or src.transform != tr:
                raise SystemExit(f"{tile}: second map grid differs from the map grid")
            second = src.read(1)
        valid_first_kal = valid
        valid = valid & (second != NODATA)
    n_valid_ours = int((ours != NODATA).sum())
    n_valid_kal = int((kal != NODATA).sum())
    # country code per pixel: 0 none, 1 civ, 2 gha (gha wins on the shared border pixels)
    country = np.zeros(shape, dtype=np.uint8)
    for code, c in enumerate(COUNTRIES, 1):
        m = cc.country_inclusion_mask(cc.load_country_geom(c), shape, tr)
        country[m] = code
    in_country = country > 0
    owned = owner_mask(tile, shape, tr, bounds)

    o_star = ours >= thr["ours_t_star"]
    o_match = ours >= thr["ours_matched"]
    k65 = kal >= thr["kalischek_065"]
    k32 = kal >= thr["kalischek_matched"]
    # one bincount per pixel set: bits ours_t*, ours_matched, kal065, kal_matched, 2 country bits
    code = (
        o_star.astype(np.uint8)
        + 2 * o_match.astype(np.uint8)
        + 4 * k65.astype(np.uint8)
        + 8 * k32.astype(np.uint8)
        + 16 * country
    )  # max 47, fits uint8
    n_bins = 64
    if second is not None:
        # two more bits for the second map, the country moves to bits 6-7 (max 191)
        code = (
            code % 16
            + 16 * (second >= thr["second_t_star"]).astype(np.uint8)
            + 32 * (second >= thr["second_matched"]).astype(np.uint8)
            + 64 * country
        )
        n_bins = 256

    def counts(sel: np.ndarray) -> np.ndarray:
        return np.bincount(code[sel], minlength=n_bins)

    extra = {}
    if second is not None:
        # pixels of each set that only the second map leaves out
        lost = valid_first_kal & (second == NODATA)
        extra = {
            "n_valid_second": int((second != NODATA).sum()),
            "n_without_second": {
                "all_valid": int(lost.sum()),
                "tile": int((lost & in_country).sum()),
                "aoi": int((lost & in_country & owned).sum()),
            },
        }
    return {
        "tile": tile,
        "shape": list(shape),
        "n_pixels": int(ours.size),
        "n_valid_ours": n_valid_ours,
        "n_valid_kalischek": n_valid_kal,
        "n_valid_both": int(valid.sum()),
        "n_in_country": int(in_country.sum()),
        "n_owned_in_country": int((in_country & owned).sum()),
        **extra,
        "sets": {
            "all_valid": counts(valid).tolist(),
            "tile": counts(valid & in_country).tolist(),
            "aoi": counts(valid & in_country & owned).tolist(),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }


def summarise(bins: np.ndarray) -> dict:
    """Shares and the cross-tab from a 64-bin count vector (see tile_stats); a 256-bin
    vector (with --second-maps) adds the second map."""
    idx = np.arange(len(bins))
    o_star, o_match = (idx & 1) > 0, (idx & 2) > 0
    k65, k32 = (idx & 4) > 0, (idx & 8) > 0
    n = int(bins.sum())
    if n == 0:
        return {"n": 0}

    def share(m: np.ndarray) -> float:
        return float(bins[m].sum() / n)

    def xtab(o: np.ndarray, k: np.ndarray) -> dict:
        return {
            "both": share(o & k),
            "ours_only": share(o & ~k),
            "kalischek_only": share(~o & k),
            "neither": share(~o & ~k),
            "agreement": share(o == k),
            "kal_cocoa_called_by_us": float(bins[o & k].sum() / max(bins[k].sum(), 1)),
            "kal_noncocoa_called_by_us": float(bins[o & ~k].sum() / max(bins[~k].sum(), 1)),
        }

    out = {
        "n": n,
        "ours_share_t_star": share(o_star),
        "ours_share_matched": share(o_match),
        "kalischek_share_065": share(k65),
        "kalischek_share_matched": share(k32),
        "ours_only_share_065": share(o_star & ~k65),
        "ours_t_star_vs_kalischek_065": xtab(o_star, k65),
        "ours_matched_vs_kalischek_matched": xtab(o_match, k32),
    }
    if len(bins) == 256:
        s_star, s_match = (idx & 16) > 0, (idx & 32) > 0

        def pair(a: np.ndarray, b: np.ndarray) -> dict:
            return {
                "both": share(a & b),
                "ours_only": share(a & ~b),
                "second_only": share(~a & b),
                "neither": share(~a & ~b),
                "agreement": share(a == b),
            }

        out.update(
            {
                "second_share_t_star": share(s_star),
                "second_share_matched": share(s_match),
                "ours_t_star_vs_second_t_star": pair(o_star, s_star),
                "ours_matched_vs_second_matched": pair(o_match, s_match),
                "second_t_star_vs_kalischek_065": xtab(s_star, k65),
                "second_matched_vs_kalischek_matched": xtab(s_match, k32),
            }
        )
    return out


def by_country(bins: np.ndarray) -> dict:
    idx = np.arange(len(bins))
    shift = 4 if len(bins) == 64 else 6  # country bits (see tile_stats)
    out = {}
    for code, c in enumerate(COUNTRIES, 1):
        sel = (idx >> shift) == code
        b = np.where(sel, bins, 0)
        out[c] = summarise(b)
    return out


def md_table(rows: list[dict], thr: dict[str, int]) -> str:
    lines = [
        f"Per tile, in-country pixels covered by both maps. Ours: window_2019-2021 at "
        f"t* (value >= {thr['ours_t_star']}); Kalischek at 0.65 (value >= {thr['kalischek_065']}) "
        f"and at matched area (value >= {thr['kalischek_matched']}).",
        "",
        "| tile | n (M px) | ours t* | Kal 0.65 | Kal matched | ours only (vs 0.65) | "
        "agreement (vs 0.65) | agreement (matched) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        s = r["summary_tile"]
        if s["n"] == 0:
            lines.append(f"| {r['tile']} | 0 | | | | | | |")
            continue
        lines.append(
            f"| {r['tile']} | {s['n'] / 1e6:.1f} | {s['ours_share_t_star']:.3f} | "
            f"{s['kalischek_share_065']:.3f} | {s['kalischek_share_matched']:.3f} | "
            f"{s['ours_only_share_065']:.3f} | "
            f"{s['ours_t_star_vs_kalischek_065']['agreement']:.3f} | "
            f"{s['ours_matched_vs_kalischek_matched']['agreement']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def md_table_second(rows: list[dict], thr: dict[str, int], label: str) -> str:
    """Per tile on the "aoi" set (study area, all three maps valid): both embeddings at
    their t* and the Kalischek map at 0.65."""
    lines = [
        f"Per tile, study-area pixels (first-match partition, in-country) where ours, {label} "
        f"and Kalischek all have values. Ours at t* (value >= {thr['ours_t_star']}), {label} at "
        f"t* (value >= {thr['second_t_star']}), Kalischek at 0.65 (value >= "
        f"{thr['kalischek_065']}); without {label} = study-area pixels with ours and Kalischek "
        f"but no {label} value.",
        "",
        f"| tile | n (M px) | without {label} | ours t* | {label} t* | Kal 0.65 | "
        f"agreement ours vs {label} | ours vs Kal | {label} vs Kal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        s = r["summary_aoi"]
        lost = r["n_without_second"]["aoi"]
        if s["n"] == 0:
            lines.append(f"| {r['tile']} | 0 | {lost / 1e6:.2f} M | | | | | | |")
            continue
        lines.append(
            f"| {r['tile']} | {s['n'] / 1e6:.1f} | {lost / max(lost + s['n'], 1):.3f} | "
            f"{s['ours_share_t_star']:.3f} | {s['second_share_t_star']:.3f} | "
            f"{s['kalischek_share_065']:.3f} | "
            f"{s['ours_t_star_vs_second_t_star']['agreement']:.3f} | "
            f"{s['ours_t_star_vs_kalischek_065']['agreement']:.3f} | "
            f"{s['second_t_star_vs_kalischek_065']['agreement']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", type=Path, default=MAPS)
    ap.add_argument("--e4", type=Path, default=E4)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--tiles", default=None, help="comma list; default all distinct tiles")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--second-maps",
        type=Path,
        default=None,
        help="a second map job of the same input on the same grids (e.g. "
        "data/maps_tessera/window_2019-2021); see the module docstring",
    )
    ap.add_argument("--second-label", default="tessera")
    args = ap.parse_args()

    manifest = json.loads((args.maps / "manifest.json").read_text())
    e4 = json.loads(args.e4.read_text())
    second = None
    if args.second_maps is not None:
        second = json.loads((args.second_maps / "manifest.json").read_text())
        if second["input"] != manifest["input"] or second["apply_years"] != manifest["apply_years"]:
            raise SystemExit(
                f"{args.second_maps}: input {second['input']} {second['apply_years']} differs "
                f"from {args.maps}: {manifest['input']} {manifest['apply_years']}"
            )
    thr = thresholds_on_grid(manifest, e4, second)
    tiles = args.tiles.split(",") if args.tiles else cc.distinct_aef_tiles()
    tiles = [t for t in tiles if t not in cc.AEF_TILE_DUPLICATES]
    bounds = cc.aef_tile_bounds()
    _log(f"{len(tiles)} tiles, thresholds on the map grid {thr}")
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(tile_stats, t, args.maps, thr, bounds, args.second_maps): t for t in tiles
        }
        for f in futs:
            r = f.result()
            r["summary_tile"] = summarise(np.array(r["sets"]["tile"]))
            r["summary_aoi"] = summarise(np.array(r["sets"]["aoi"]))
            r["summary_all_valid"] = summarise(np.array(r["sets"]["all_valid"]))
            rows.append(r)
            s = r["summary_tile"]
            _log(
                f"  {r['tile']}: in-country {r['n_in_country'] / 1e6:.1f} M px, owned "
                f"{r['n_owned_in_country'] / 1e6:.1f} M; ours {s.get('ours_share_t_star', 0):.3f} "
                f"Kal065 {s.get('kalischek_share_065', 0):.3f} "
                f"Kal matched {s.get('kalischek_share_matched', 0):.3f} "
                f"({r['elapsed_s']:.0f}s, total {time.time() - t0:.0f}s)"
            )
    rows.sort(key=lambda r: r["tile"])

    aoi_bins = np.sum([np.array(r["sets"]["aoi"]) for r in rows], axis=0)
    summary = {
        "job": manifest["job"],
        "maps": str(args.maps),
        "map_git_hash": manifest.get("git_hash"),
        "aef_manifest_hash": manifest.get("aef_manifest_hash"),
        "kalischek_tiles": str(KDIR),
        "thresholds_on_map_grid": thr,
        "n_tiles": len(rows),
        "tiles": [r["tile"] for r in rows],
        "n_pixels_aoi": int(aoi_bins.sum()),
        "n_in_country_owned": int(sum(r["n_owned_in_country"] for r in rows)),
        "aoi": summarise(aoi_bins),
        "aoi_by_country": by_country(aoi_bins),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if second is not None:
        lost = {k: int(sum(r["n_without_second"][k] for r in rows)) for k in ("tile", "aoi")}
        summary["second"] = {
            "label": args.second_label,
            "maps": str(args.second_maps),
            "job": second["job"],
            "embedding": second.get("embedding"),
            "map_git_hash": second.get("git_hash"),
            "tessera_store": second.get("tessera_store"),
            "t_star_on_map_grid": second["t_star_on_map_grid"],
            "t_matched": second["t_matched"],
            # study-area pixels with ours and Kalischek but no value in the second map
            "n_pixels_aoi_without_second": lost["aoi"],
            "share_aoi_without_second": lost["aoi"] / max(lost["aoi"] + summary["n_pixels_aoi"], 1),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "per_tile.json").write_text(json.dumps(rows, indent=1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.out / "per_tile.md").write_text(
        md_table(rows, thr)
        if second is None
        else md_table(rows, thr) + "\n" + md_table_second(rows, thr, args.second_label)
    )
    a = summary["aoi"]
    _log(
        f"AOI (partitioned, in-country, both maps valid): {a['n']:,} px; ours t* "
        f"{a['ours_share_t_star']:.4f}, Kalischek 0.65 {a['kalischek_share_065']:.4f}, "
        f"Kalischek matched {a['kalischek_share_matched']:.4f}; agreement vs 0.65 "
        f"{a['ours_t_star_vs_kalischek_065']['agreement']:.4f}"
    )
    for c, s in summary["aoi_by_country"].items():
        _log(
            f"  {c}: {s['n']:,} px; ours {s['ours_share_t_star']:.4f}, Kal 0.65 "
            f"{s['kalischek_share_065']:.4f}, Kal matched {s['kalischek_share_matched']:.4f}"
        )
    if second is not None:
        lab, sc = args.second_label, summary["second"]
        _log(
            f"{lab}: t* {a['second_share_t_star']:.4f}, matched {a['second_share_matched']:.4f}; "
            f"agreement with ours at t* {a['ours_t_star_vs_second_t_star']['agreement']:.4f}, "
            f"with Kalischek 0.65 {a['second_t_star_vs_kalischek_065']['agreement']:.4f}; "
            f"study-area pixels without a {lab} value {sc['n_pixels_aoi_without_second']:,} "
            f"({sc['share_aoi_without_second']:.4f})"
        )
    _log(f"wrote {args.out} ({summary['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
