"""Merge the heads of a later sweep run into an existing run folder (C2.7, MLP later).

The MLP runs last (OlmoEarth v1.3 plan, section 3): the base run is a sweep with
`--models lr,rf,xgb`, and the MLP comes from a second `aef_yearwindow_sweep.py --models mlp
--fit-only --cache <same cache>` run with the same seed. This tool copies the second run's
models of the merged heads into the base run folder and adds their entries to the base run's
files, so rq1_eval.py sees one run with all four heads:

    model_<key>.joblib + .meta.json   copied for every metrics.json key of a merged head
    metrics.json                      windows / pooled entries of the merged heads added
    run_config.json                   models list extended; merged_heads records the source
    cost_log.json                     the added run's stages appended (tagged merged_from)

It refuses (and changes nothing) when the two runs differ in dataset cache key (the cache
file name), seed, years, windows, pooled flag, embedding, dims, class weight, region, store
fingerprint, held-out cells (holdout_cells_sha256) or training class drop
(drop_train_classes), or when the CV folds differ (per fold
test size and positive share of each added entry against a base entry of the same window
and mode, since the folds depend only on the cache rows and the seed). It never overwrites:
a key or model file of the merged heads already in the base run stops it. The base files
are kept as <name>.pre_merge_<timestamp> before they are rewritten.

Afterwards rq1_eval.py must be rerun on the base run (all heads, not only the merged one:
head_comparison.json, map_head_rule.json and the summary hold every head), then
rq1_paper_tables.py.

    uv run python scripts/merge_heads.py --base <run> --add <mlp run> [--models mlp] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# run_config keys that must agree (absent on both sides counts as equal)
SAME_KEYS = (
    "seed",
    "years",
    "windows",
    "pooled",
    "embedding",
    "n_dims",
    "class_weight",
    "region",
    "store_fingerprint",
    "holdout_cells_sha256",
    "drop_train_classes",
)


class MergeError(SystemExit):
    """The runs cannot be merged; nothing was changed."""


def _load(path: Path) -> dict:
    if not path.is_file():
        raise MergeError(f"missing {path}")
    return json.loads(path.read_text())


def _fold_signature(entry: dict) -> list[tuple[int, float]] | None:
    folds = (entry.get("cv") or {}).get("per_fold")
    if not folds:
        return None
    return [(int(f["n_test"]), float(f["pos_frac_test"])) for f in folds]


def check_runs(base_cfg: dict, add_cfg: dict) -> list[str]:
    """Differences between the two run configs that forbid a merge."""
    problems = []
    a = Path(str(base_cfg.get("dataset_cache") or "")).name
    b = Path(str(add_cfg.get("dataset_cache") or "")).name
    if not a or a != b:
        problems.append(f"dataset cache key differs: {a or 'none'} vs {b or 'none'}")
    problems += [
        f"{k} differs: {base_cfg.get(k)!r} vs {add_cfg.get(k)!r}"
        for k in SAME_KEYS
        if base_cfg.get(k) != add_cfg.get(k)
    ]
    return problems


def plan_merge(base: Path, add: Path, heads: set[str]) -> dict[str, Any]:
    """Everything the merge would write, after every check; raises MergeError."""
    base_cfg, add_cfg = _load(base / "run_config.json"), _load(add / "run_config.json")
    base_m, add_m = _load(base / "metrics.json"), _load(add / "metrics.json")
    problems = check_runs(base_cfg, add_cfg)
    already = heads & set(base_cfg.get("models", []))
    if already:
        problems.append(f"base run already has the head(s) {sorted(already)}")
    missing = heads - set(add_cfg.get("models", []))
    if missing:
        problems.append(
            f"added run has no {sorted(missing)} models (models {add_cfg.get('models')})"
        )
    entries: dict[str, dict[str, dict]] = {"windows": {}, "pooled": {}}
    for block in entries:
        base_block = base_m.get(block) or {}
        for key, e in (add_m.get(block) or {}).items():
            if e.get("model") not in heads:
                continue
            if key in base_block:
                problems.append(f"metrics.json {block}/{key} already in the base run")
                continue
            sig = _fold_signature(e)
            ref = [
                (k, r)
                for k, r in base_block.items()
                if r.get("window") == e.get("window") and r.get("model") not in heads
            ]
            if not ref:
                problems.append(f"{block}/{key}: no base entry of window {e.get('window')}")
            elif sig is None:
                problems.append(f"{block}/{key}: no per-fold CV record to compare folds")
            else:
                for k, r in ref:
                    if _fold_signature(r) != sig:
                        problems.append(
                            f"{block}/{key}: CV folds differ from base {k} (test size / "
                            "positive share per fold)"
                        )
            entries[block][key] = e
    keys = [k for b in entries.values() for k in b]
    if not keys and not problems:
        problems.append(f"added run has no metrics.json entries of {sorted(heads)}")
    files = []
    for key in keys:
        for suffix in (".joblib", ".meta.json"):
            src = add / f"model_{key}{suffix}"
            dst = base / src.name
            if not src.is_file():
                problems.append(f"missing {src}")
            elif dst.exists():
                problems.append(f"{dst} exists (never overwritten)")
            else:
                files.append((src, dst))
    if problems:
        raise MergeError("refusing to merge:\n  " + "\n  ".join(problems))
    models = list(base_cfg.get("models", []))
    models += [h for h in add_cfg.get("models", []) if h in heads and h not in models]
    new_cfg = {
        **base_cfg,
        "models": models,
        "merged_heads": [
            *base_cfg.get("merged_heads", []),
            {
                "from": str(add),
                "heads": sorted(heads),
                "keys": keys,
                "merged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        ],
    }
    new_m = dict(base_m)
    for block, add_entries in entries.items():
        if add_entries:
            new_m[block] = {**(base_m.get(block) or {}), **add_entries}
    cost = None
    if (add / "cost_log.json").is_file():
        add_cost = _load(add / "cost_log.json")
        tagged = [
            {**st, "counters": {**(st.get("counters") or {}), "merged_from": str(add)}}
            for st in add_cost.get("stages", [])
        ]
        if (base / "cost_log.json").is_file():
            cost = _load(base / "cost_log.json")
            cost["stages"] = [*cost.get("stages", []), *tagged]
            cost.setdefault("merged_from", []).append(
                {k: add_cost.get(k) for k in ("meta", "host", "cpu_count", "gpu")}
            )
        else:
            cost = {**add_cost, "stages": tagged}
        cost["totals"] = {
            "wall_s": sum(s.get("wall_s", 0.0) for s in cost["stages"]),
            "cpu_s": sum(s.get("cpu_s", 0.0) for s in cost["stages"]),
            "peak_rss_mib": max((s.get("peak_rss_mib", 0.0) for s in cost["stages"]), default=0.0),
        }
    return {"run_config": new_cfg, "metrics": new_m, "cost_log": cost, "files": files, "keys": keys}


def apply_merge(base: Path, plan: dict[str, Any]) -> list[Path]:
    """Copy the model files, back up and rewrite the base json files; returns the backups."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for src, dst in plan["files"]:
        shutil.copy2(src, dst)
    backups = []
    for name, doc in (
        ("metrics.json", plan["metrics"]),
        ("run_config.json", plan["run_config"]),
        ("cost_log.json", plan["cost_log"]),
    ):
        if doc is None:
            continue
        path = base / name
        if path.is_file():
            bak = path.with_name(f"{name}.pre_merge_{stamp}")
            shutil.copy2(path, bak)
            backups.append(bak)
        path.write_text(json.dumps(doc, indent=2) + ("\n" if name == "cost_log.json" else ""))
    return backups


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base", type=Path, required=True, help="run folder to merge into")
    ap.add_argument("--add", type=Path, required=True, help="run folder with the later heads")
    ap.add_argument("--models", default="mlp", help="heads to merge (comma list)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    heads = {h.strip() for h in args.models.split(",") if h.strip()}
    plan = plan_merge(args.base, args.add, heads)
    print(f"merge {sorted(heads)} from {args.add} into {args.base}: keys {plan['keys']}")
    for src, dst in plan["files"]:
        print(f"  copy {src.name} -> {dst.parent}")
    if args.dry_run:
        print("dry run: nothing written")
        return
    backups = apply_merge(args.base, plan)
    print(f"done; previous files kept as {[b.name for b in backups]}")
    print(
        "Rerun rq1_eval.py on the base run (all heads: head_comparison, map head rule and "
        "summary cover every head), then rq1_paper_tables.py."
    )


if __name__ == "__main__":
    sys.exit(main())
