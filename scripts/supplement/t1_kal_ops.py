"""Per-product Kalischek matched-area threshold for t1_kalischek_tiles.py --e4.

e4_kalischek_units.py (E4) picks the Kalischek threshold whose share on the AOI sample is
closest to our reference share (rq1_eval_summary.json reference_shares[head]); it runs for
AEF only (E4_G). This applies the same rule to any product: the reference share of a
product comes from the AOI-sample pixels embedded in every year of its own sample (rq1_eval
AoiSample), so the Kalischek values (Kband_G aux_pixels.npz, AEF sample order) are masked
with that product's all-years-embedded mask before the threshold is chosen, and the masked
length must equal the reference's n_sample (as E4 checks). The product's sample must be of
the same pixels in the same order (tile, row, col checked) and its sha256 must be the one
the reference share was computed on.

    uv run python scripts/supplement/t1_kal_ops.py --aux data/results/Kband_G/aux_pixels.npz \\
        --results data/results/h200_gh/results/GH_tessera \\
        --sample data/results/aoi_sample_tessera_2019-2025.npz \\
        --out data/results/T1_G/inputs/kal_ops_tessera.json

Writes {"operating_points": {"kalischek": {"kalischek_065", "matched_area"}}, "matched_area": ...},
the part of e4_result.json that t1_kalischek_tiles.py reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
import compass_eval as ce

KALISCHEK_NODATA = 255
PUBLISHED_THRESHOLD = 0.65
MAP_GRID = 0.01


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def all_years_embedded(emb: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """(n, T, D) sample -> (n,) bool: every year's vector non-zero (rq1_eval AoiSample)."""
    out = np.empty(len(emb), dtype=bool)
    for i in range(0, len(emb), chunk):
        e = np.asarray(emb[i : i + chunk])
        out[i : i + chunk] = ~np.any(np.all(e == 0, axis=2), axis=1)
    return out


def kal_ops(kal_p100: np.ndarray, embedded: np.ndarray, ref: dict) -> dict:
    """Kalischek operating points on the product's reference pixels (E4 rule)."""
    if len(kal_p100) != len(embedded):
        raise SystemExit(f"aux holds {len(kal_p100)} rows, the sample {len(embedded)}")
    kal_ref = kal_p100[embedded]
    if len(kal_ref) != int(ref["n_sample"]):
        raise SystemExit(
            f"{len(kal_ref)} all-years-embedded pixels, the reference share has "
            f"n_sample {ref['n_sample']}"
        )
    valid = kal_ref != KALISCHEK_NODATA
    kal = kal_ref[valid].astype(np.float64) / 100.0
    t, achieved = ce.threshold_for_share(kal, float(ref["share"]), step=MAP_GRID)
    return {
        "operating_points": {
            "kalischek": {"kalischek_065": PUBLISHED_THRESHOLD, "matched_area": round(float(t), 2)}
        },
        "matched_area": {
            "reference_share": float(ref["share"]),
            "n_sample": int(ref["n_sample"]),
            "kalischek_threshold": round(float(t), 2),
            "kalischek_achieved_share": float(achieved),
            "kalischek_share_at_065": float(ce.mapped_share(kal, PUBLISHED_THRESHOLD)),
            "n_sample_kalischek_valid": int(valid.sum()),
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aux", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True, help="the product's GH rq1_eval output")
    ap.add_argument("--sample", type=Path, required=True, help="the product's AOI sample npz")
    ap.add_argument("--head", default="xgb")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    ref = json.loads((a.results / "rq1_eval_summary.json").read_text())["reference_shares"][a.head]
    sha = file_sha256(a.sample)
    if ref.get("aoi_sample_sha256") not in (None, sha):
        raise SystemExit(f"{a.sample}: sha256 {sha}, the reference used {ref['aoi_sample_sha256']}")
    aux = np.load(a.aux, allow_pickle=False)
    with np.load(a.sample, allow_pickle=False) as z:
        for k in ("tile", "row", "col"):
            if not np.array_equal(z[k], aux[k]):
                raise SystemExit(f"{a.sample} and {a.aux} differ in {k} (not the same pixel order)")
        emb = all_years_embedded(z["embeddings"])
    out = kal_ops(aux["kalischek_p100"], emb, ref)
    out["matched_area"] |= {
        "reference": f"{a.results}/rq1_eval_summary.json reference_shares.{a.head}",
        "sample": str(a.sample),
        "sample_sha256": sha,
        "aux": str(a.aux),
        "n_all_years_embedded": int(emb.sum()),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    ma = out["matched_area"]
    print(
        f"{a.results.name}: share {ma['reference_share']:.4f} on {ma['n_sample']:,} px -> "
        f"Kalischek {ma['kalischek_threshold']:.2f} (achieved {ma['kalischek_achieved_share']:.4f}, "
        f"share at 0.65 {ma['kalischek_share_at_065']:.4f})"
    )


if __name__ == "__main__":
    main()
