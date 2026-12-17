"""R15: effect of setting the shared target share on TESSERA's valid study-area sample pixels.

The area-matched threshold of a model is the 0.01 step whose mapped share on the study-area
sample comes closest to the shared target share (0.3164). For TESSERA the share is measured on
the sample pixels with a TESSERA embedding in every year 2019-2025 only (548,768 of 604,095;
rq1_eval drops the others). TESSERA has no prediction on the missing pixels, so the effect is
measured with the AEF and OlmoEarth base models (GH runs, XGBoost trained on 2019-2021), which
predict every sample pixel: per window, the threshold on the full sample (reproduces the GS
area-matched threshold, checked), the share mapped on the TESSERA-valid and TESSERA-missing
pixels at that threshold, the threshold set on the TESSERA-valid subset instead, and the share
of the full sample that threshold maps. If TESSERA behaved like these models, the last number
is how much of the study area its area-matched map covers instead of the shared share.

Inputs: the study-area samples whose SHA256 the GS runs record (checked), and the GH run models.

    uv run python scripts/supplement/tessera_share_effect.py [--out DIR]

Writes <out>/tessera_share_effect.json (default <results_root>/R15_tessera_share).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_eval as ce  # noqa: E402

RESULTS = cc.RESULTS_ROOT
SHARE = 0.3164  # results_v2_sources.yaml reference_share
GRID = 0.01
WINDOWS = ([2019, 2020, 2021], [2023, 2024, 2025])
RUNS = {  # GH base runs (results_v2_sources.yaml run_configs)
    "aef": "h200_gh/runs/aef/yrwindow_20261101_054601_drop-galamsey",
    "olmo": "h200_gh/runs/olmo/yrwindow_20261101_070058_drop-galamsey",
}
SAMPLES = {  # the samples of the GS runs (GS_<p>/rq1_eval_summary.json aoi_sample_sha256)
    "aef": RESULTS / "aoi_sample_aef_2019-2025.npz",
    "olmo": RESULTS / "aoi_sample_olmo_2019-2025.npz",
    "tessera": RESULTS / "aoi_sample_tessera_2019-2025.npz",
}
GS = {p: RESULTS / f"h200_g/GS_{p}/rq1_eval_summary.json" for p in SAMPLES}
CHUNK = 100_000
RSS_LIMIT_GIB = 24.0


def rss_guard(limit_gib: float) -> None:
    """Exit the process when VmRSS passes limit_gib (a systemd MemoryMax was not enforced on
    the machine that ran this)."""

    def watch() -> None:
        while True:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        gib = int(line.split()[1]) / 2**20
                        if gib > limit_gib:
                            print(f"RSS {gib:.1f} GiB > {limit_gib} GiB, abort", flush=True)
                            os._exit(3)
            time.sleep(1.0)

    threading.Thread(target=watch, daemon=True).start()


def peak_rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_describe() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def file_info(p: Path) -> dict:
    st = p.stat()
    return {
        "path": str(p),
        "size_bytes": st.st_size,
        "mtime": dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        "sha256": sha256_file(p),
    }


def wkey(w: list[int]) -> str:
    return f"window_{w[0]}-{w[-1]}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=RESULTS / "R15_tessera_share")
    args = ap.parse_args()
    rss_guard(RSS_LIMIT_GIB)
    t0 = time.time()

    gs = {p: json.loads(f.read_text()) for p, f in GS.items()}
    samples = {p: file_info(f) for p, f in SAMPLES.items()}
    for p, info in samples.items():
        if info["sha256"] != gs[p]["aoi_sample_sha256"]:
            raise SystemExit(f"{info['path']}: SHA256 differs from the GS {p} run")

    ts = np.load(SAMPLES["tessera"])
    lon, lat = ts["lon"], ts["lat"]
    E = ts["embeddings"]  # (N, T, 128), zeros where unembedded
    valid = ~np.any(np.all(E == 0, axis=2), axis=1)
    del E, ts
    n_gs_tess = gs["tessera"]["models"]["2019-2021_xgb"]["inputs"]["window_2019-2021"][
        "matched_area"
    ]["n_sample"]
    if int(valid.sum()) != n_gs_tess:
        raise SystemExit(f"TESSERA-valid pixels {int(valid.sum())} != GS n_sample {n_gs_tess}")
    print(f"sample {len(valid):,} pixels, TESSERA-valid {int(valid.sum()):,}", flush=True)

    out: dict = {
        "what": "area-matched threshold (share 0.3164, 0.01 grid) of the AEF and OlmoEarth GH "
        "2019-2021 XGBoost models on the full study-area sample versus the TESSERA-valid subset",
        "target_share": SHARE,
        "grid": GRID,
        "n_sample": len(valid),
        "n_tessera_valid": int(valid.sum()),
        "n_tessera_missing": int((~valid).sum()),
        "tessera_gs_thresholds": {
            wkey(w): gs["tessera"]["models"]["2019-2021_xgb"]["inputs"][wkey(w)]["matched_area"][
                "threshold"
            ]
            for w in WINDOWS
        },
        "products": {},
    }
    models = {}
    for prod, run_rel in RUNS.items():
        tp = time.time()
        mpath = RESULTS / run_rel / "model_2019-2021_xgb.joblib"
        models[prod] = file_info(mpath)
        pipe = joblib.load(mpath)
        s = np.load(SAMPLES[prod])
        if not (np.array_equal(s["lon"], lon) and np.array_equal(s["lat"], lat)):
            raise SystemExit(f"{prod} sample is not in the TESSERA sample's pixel order")
        years = [int(y) for y in s["years"]]
        emb = s["embeddings"]
        res = {}
        for w in WINDOWS:
            idx = [years.index(y) for y in w]
            p = np.empty(len(lon), dtype=np.float64)
            for a in range(0, len(lon), CHUNK):
                X = np.ascontiguousarray(emb[a : a + CHUNK][:, idx, :], dtype=np.float32)
                p[a : a + CHUNK] = pipe.predict_proba(X.reshape(len(X), -1))[:, 1]
            t_full, sh_full = ce.threshold_for_share(p, SHARE, step=GRID)
            ref = gs[prod]["models"]["2019-2021_xgb"]["inputs"][wkey(w)]["matched_area"]
            if abs(t_full - ref["threshold"]) > 1e-9 or abs(sh_full - ref["achieved_share"]) > 1e-9:
                raise SystemExit(
                    f"{prod} {wkey(w)}: threshold {t_full} / share {sh_full} do not reproduce "
                    f"GS {ref['threshold']} / {ref['achieved_share']}"
                )
            t_val, sh_val = ce.threshold_for_share(p[valid], SHARE, step=GRID)
            res[wkey(w)] = {
                "threshold_full_sample": t_full,
                "share_full_sample_at_threshold_full": sh_full,
                "share_tessera_valid_at_threshold_full": float((p[valid] >= t_full).mean()),
                "share_tessera_missing_at_threshold_full": float((p[~valid] >= t_full).mean()),
                "threshold_tessera_valid_subset": t_val,
                "share_tessera_valid_at_threshold_valid": sh_val,
                "share_full_sample_at_threshold_valid": float((p >= t_val).mean()),
                "threshold_change_valid_minus_full": round(t_val - t_full, 10),
                "share_change_full_sample": float((p >= t_val).mean()) - sh_full,
            }
            print(prod, wkey(w), json.dumps(res[wkey(w)]), flush=True)
        res["seconds"] = round(time.time() - tp, 1)
        out["products"][prod] = res
        del emb, s, pipe

    out["provenance"] = {
        "script": "scripts/supplement/tessera_share_effect.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_describe": git_describe(),
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "host": os.uname().nodename,
        "run_configs": {p: str(RESULTS / r / "run_config.json") for p, r in RUNS.items()},
        "models": models,
        "samples": samples,
        "gs_results": {p: str(f) for p, f in GS.items()},
        "tile_list": "study-area sample of scripts/aoi_sample.py (43 distinct AEF tiles, "
        "first-match partition); TESSERA and OlmoEarth samples read at its pixel centres",
        "seconds": round(time.time() - t0, 1),
        "peak_rss_gib": round(peak_rss_gib(), 2),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    f = args.out / "tessera_share_effect.json"
    f.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
