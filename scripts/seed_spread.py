"""Seed spread of rq1_eval outputs (R4, 2026-10-30): mean and standard deviation over the
head-seed replicates of one fit (--head-seed, the same dataset cache), as Corley et al.
2026 (arXiv 2605.12678) ask for headline tables (mean +- std over at least 3 seeds).

Reads two or more rq1_eval output folders (e.g. data/results/R_aef, R_aef_hs1, R_aef_hs2),
refuses folders that differ in anything but the head seed (dataset cache, held-out cells,
AOI sample, bootstrap seed, dropped held-out or training classes) or that repeat a head
seed, and writes per configuration, evaluation file and set the mean, std (ddof 1), min,
max and per-seed values of:

    threshold_free/{pixel,unit_mean}/point/{auroc,auprc}
    operating_points/{own_t_star,matched_area}/{pixel,unit_mean,unit_primary,unit_vote}/
        per_class_called_cocoa/<class>

The paired bootstrap intervals of one seed stay what they are (test-sampling spread); this
adds the training spread next to them.

    uv run python scripts/seed_spread.py --runs data/results/R_aef data/results/R_aef_hs1 \\
        data/results/R_aef_hs2 --out data/results/R_aef_seeds.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SAME = (
    "cache_key",
    "holdout_cells_hash",
    "aoi_sample_sha256",
    "bootstrap_seed",
    "data_seed",
    "drop_classes",
    "train_drop_classes",
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def eval_files(run: Path) -> dict[str, Path]:
    """'<config>/<eval>.json' -> path, for every per-configuration result of a run. Files
    in other subfolders (kalischek_band/, young_farm_trajectory/, ...) have no 'sets' and
    'training_seed' and are left out."""
    out = {}
    for p in sorted(run.glob("*/*.json")):
        doc = json.loads(p.read_text())
        if isinstance(doc, dict) and "sets" in doc and "training_seed" in doc:
            out[f"{p.parent.name}/{p.stem}"] = p
    return out


def identity(doc: dict) -> dict:
    seeds = doc.get("seeds") or {}
    cache = (doc.get("data_paths") or {}).get("cache")
    return {
        # The cache file name carries the full build key; the folder differs per host.
        "cache_key": Path(cache).name if cache else None,
        "holdout_cells_hash": doc.get("holdout_cells_hash"),
        "aoi_sample_sha256": doc.get("aoi_sample_sha256"),
        "bootstrap_seed": seeds.get("bootstrap"),
        # Outputs from before ec9be6e have no seeds['data']: there the training seed was
        # the sweep's --seed, i.e. the data seed.
        "data_seed": seeds.get("data", doc.get("training_seed")),
        "training_seed": doc.get("training_seed"),
        # Galamsey sensitivity: held-out classes dropped by rq1_eval --drop-classes and
        # training classes dropped by the sweep (absent = none), never averaged across.
        "drop_classes": sorted((doc.get("data_paths") or {}).get("drop_classes") or []),
        "train_drop_classes": sorted((doc.get("train_class_drop") or {}).get("classes") or []),
    }


def metrics(set_doc: dict) -> dict[str, float]:
    """The headline numbers of one set, keyed by their path."""
    out: dict[str, float] = {}
    tf = set_doc.get("threshold_free") or {}
    for level in ("pixel", "unit_mean"):
        for name, v in ((tf.get(level) or {}).get("point") or {}).items():
            if isinstance(v, (int, float)):
                out[f"threshold_free/{level}/{name}"] = float(v)
    ops = set_doc.get("operating_points") or {}
    for op in ("own_t_star", "matched_area"):
        for level in ("pixel", "unit_mean", "unit_primary", "unit_vote"):
            pc = ((ops.get(op) or {}).get(level) or {}).get("per_class_called_cocoa") or {}
            for cls, v in pc.items():
                if isinstance(v, dict) and isinstance(v.get("point"), (int, float)):
                    out[f"{op}/{level}/called_cocoa/{cls}"] = float(v["point"])
    return out


def spread(runs: list[Path]) -> dict:
    if len(runs) < 2:
        raise SystemExit("--runs: give at least two rq1_eval output folders")
    files = [eval_files(r) for r in runs]
    common = sorted(set.intersection(*(set(f) for f in files)))
    if not common:
        raise SystemExit("--runs: no evaluation file is common to all folders")
    missing = sorted(set.union(*(set(f) for f in files)) - set(common))
    result: dict = {"runs": [str(r) for r in runs], "not_in_all_runs": missing, "evals": {}}
    seeds: list | None = None
    for key in common:
        docs = [json.loads(f[key].read_text()) for f in files]
        ids = [identity(d) for d in docs]
        if any(i["cache_key"] is None for i in ids):
            raise SystemExit(f"{key}: no data_paths.cache to tell the dataset apart")
        for field in SAME:
            vals = {json.dumps(i[field]) for i in ids}
            if len(vals) > 1:
                raise SystemExit(f"{key}: runs differ in {field} ({sorted(vals)})")
        s = [i["training_seed"] for i in ids]
        if len(set(map(str, s))) < len(s):
            raise SystemExit(f"{key}: head seeds repeat ({s}); give one folder per seed")
        if seeds is None:
            seeds = s
        elif s != seeds:
            raise SystemExit(f"{key}: head seeds {s} differ from {seeds} of other files")
        sets = {}
        for set_key in sorted(set.intersection(*(set(d.get("sets") or {}) for d in docs))):
            per = [metrics(d["sets"][set_key]) for d in docs]
            out = {}
            for m in sorted(set.intersection(*(set(p) for p in per))):
                v = np.array([p[m] for p in per])
                out[m] = {
                    "mean": float(v.mean()),
                    "std": float(v.std(ddof=1)),
                    "min": float(v.min()),
                    "max": float(v.max()),
                    "values": v.tolist(),
                }
            sets[set_key] = out
        result["evals"][key] = sets
    result["head_seeds"] = seeds
    result["identity"] = {k: ids[0][k] for k in SAME}
    return result


def summary(res: dict) -> str:
    lines = [f"head seeds {res['head_seeds']}; runs: {', '.join(res['runs'])}"]
    for key, sets in res["evals"].items():
        cfg, ev = key.split("/", 1)
        if not ev.startswith("window_") or not ev.endswith(cfg.split("_")[0]):
            continue  # training-window rows only
        cells = []
        for set_key in ("field_sets", "ghana", "coldci"):
            m = sets.get(set_key, {}).get("threshold_free/unit_mean/auroc")
            if m:
                cells.append(f"{set_key} {m['mean']:.3f} +- {m['std']:.3f}")
        lines.append(f"  {cfg:28s} site AUROC: " + " | ".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    res = spread(args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    text = summary(res)
    args.out.with_suffix(".txt").write_text(text + "\n")
    _log(text)
    if res["not_in_all_runs"]:
        _log(f"not in every run (left out): {', '.join(res['not_in_all_runs'])}")
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
