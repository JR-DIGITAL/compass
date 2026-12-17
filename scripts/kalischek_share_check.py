"""Gate 2 check: Kalischek 2023 cocoa share versus ours on the AOI sample pixels.

Reads kalischek_prob_<tile>_uint8.tif (P x 100, 255 nodata, on the AEF tile grid) at the
sample's (tile, row, col), predicts the concat window models of --heads (default xgb,
trained on the spec's training window) of --run on the same pixels and prints shares at
several thresholds plus a cross-tab against Kalischek P >= 0.65. Writes
--out (rq1_paper_tables reads <results>/kalischek_share_check.json, copy it there; read by rq1_paper_tables.kalischek_macros). AOI
pixels only: no held-out units, so no class drop applies.

--run, --results and --sample are required (the old B1 paths are in the help texts); a
TESSERA or OlmoEarth sample takes its tile shapes from the AEF sample it was read at.

    uv run python scripts/kalischek_share_check.py --run RUN --results GH_aef \\
        --sample data/results/aoi_sample_aef_2019-2025.npz --out OUT.json [--heads xgb,lr]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import rq1_eval as rq  # noqa: E402

# Kalischek et al. 2023 probability map cut to the AEF tile grids (kalischek_to_tiles.py)
KDIR = cc.DATA_PATHS.get("kalischek_tiles_dir", REPO / "data/auxiliary/kalischek_tiles")
# The old capped B1 inputs, named in the help texts only (--run/--results/--sample required)
RUN = REPO / "data/aef/yrwindow_20261011_091359"
RESULTS = REPO / "data/results/B1_aef"
NPZ = REPO / "data/results/aoi_sample_aef_2019-2025.npz"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help=f"sweep run folder (old B1: {RUN})")
    ap.add_argument(
        "--results", type=Path, required=True, help=f"its rq1_eval output (old B1: {RESULTS})"
    )
    ap.add_argument(
        "--sample", type=Path, required=True, help=f"the product's AOI sample .npz (AEF: {NPZ})"
    )
    ap.add_argument("--heads", default="xgb", help="comma list of window heads (default xgb)")
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output .json (not into the staged rq1_eval output; old B1: "
        "<B1>/kalischek_share_check.json)",
    )
    args = ap.parse_args(argv)
    args.heads = rq.parse_heads(args.heads)
    return args


def main(argv: list[str] | None = None) -> None:
    import kalischek_band_check as kb

    args = parse_args(argv)
    out = args.out
    rq.check_results_run(args.results, args.run)
    train = rq.training_years(rq.load_spec(rq.DEFAULT_SPEC))
    models = {h: rq.find_model(args.run, h, "concat", train) for h in args.heads}

    t0 = time.time()
    z = np.load(args.sample, allow_pickle=False)
    emb, years = z["embeddings"], [int(y) for y in z["years"]]
    tile, row, col = z["tile"].astype(str), z["row"], z["col"]
    side = kb.sample_side(args.sample)
    n = len(tile)
    print(f"sample {n:,} pixels, {len(np.unique(tile))} owning tiles", flush=True)

    # Kalischek values at the sample pixels
    k = np.full(n, 255, dtype=np.uint8)
    for t in np.unique(tile):
        idx = np.flatnonzero(tile == t)
        p = KDIR / f"kalischek_prob_{t}_uint8.tif"
        if not p.exists():
            print(f"  {t}: MISSING {p.name}", flush=True)
            continue
        with rasterio.open(p) as src:
            shp = [src.height, src.width]
            if shp != side["tiles"][t]["shape"]:
                print(f"  {t}: shape {shp} != AEF {side['tiles'][t]['shape']}", flush=True)
            band = src.read(1)
        k[idx] = band[row[idx], col[idx]]
        print(
            f"  {t}: {len(idx):,} px, nodata {(k[idx] == 255).sum():,} ({time.time() - t0:.0f}s)",
            flush=True,
        )

    valid = k != 255
    kp = k[valid].astype(np.float64) / 100.0
    print(f"Kalischek valid {valid.sum():,} of {n:,} (nodata {(~valid).sum():,})", flush=True)

    res: dict = {"n_sample": int(n), "kalischek_valid": int(valid.sum())}
    res["kalischek_share"] = {str(t): float((kp >= t).mean()) for t in (0.5, 0.65, 0.8)}
    print("Kalischek share:", res["kalischek_share"], flush=True)

    ours: dict = {}
    for head, m in models.items():
        key = m["config_key"]
        pipe = joblib.load(m["path"])
        ev = json.loads((args.results / key / "window_2019-2021.json").read_text())
        tstar = float(ev["thresholds"]["own_t_star"])
        for w in ([2019, 2020, 2021], [2023, 2024, 2025]):
            inp = rq.window_input(w)
            pr = rq.predict(pipe, emb, years, inp, 100_000)
            pv = pr[valid]
            shares = {str(t): float((pv >= t).mean()) for t in (0.3, 0.5, 0.65, 0.8)}
            shares["t_star"] = float((pv >= tstar).mean())
            both = {}
            for name, t in (("t_star", tstar), ("0.65", 0.65)):
                a, b = pv >= t, kp >= 0.65
                both[name] = {
                    "ours_only": float((a & ~b).mean()),
                    "kal_only": float((~a & b).mean()),
                    "both": float((a & b).mean()),
                    "neither": float((~a & ~b).mean()),
                    "agreement": float((a == b).mean()),
                    "kal_cocoa_called_by_us": float(a[b].mean()) if b.any() else None,
                    "kal_noncocoa_called_by_us": float(a[~b].mean()) if (~b).any() else None,
                }
            # mean of ours on Kalischek-cocoa, Kalischek-non-cocoa (P <= 0.02) and band pixels
            strata = {
                "kal_ge065": float(pv[kp >= 0.65].mean()),
                "kal_le002": float(pv[kp <= 0.02].mean()),
                "kal_mid": float(pv[(kp > 0.02) & (kp < 0.65)].mean()),
                "n_kal_le002": int((kp <= 0.02).sum()),
                "n_kal_mid": int(((kp > 0.02) & (kp < 0.65)).sum()),
            }
            ours[f"{head}_{inp.key}"] = {
                "t_star": tstar,
                "share": shares,
                "vs_kalischek_065": both,
                "mean_p_by_kalischek_stratum": strata,
            }
            print(f"{head} {inp.key}: t*={tstar:.3f} share {shares}", flush=True)
            print(f"   vs Kalischek>=0.65: {json.dumps(both)}", flush=True)
            print(f"   mean p by stratum: {strata}", flush=True)
    res["ours"] = ours
    res["elapsed_s"] = time.time() - t0
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out} ({res['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
