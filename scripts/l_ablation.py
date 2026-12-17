"""C3-a ablations by subsampling one dataset cache (OlmoEarth v1.3 plan, C2.6).

One process loads the training rows of the cache once (the training-window years only, read
through a memory map when the cache stores its stacks uncompressed) and fits every config
with the helpers of scripts/x2_transfer.py, as scripts/l_labels.py does: same labels,
buffers, held-out cells and bootstrap draws as the base run; each subset with its own
grouped five-fold split (cc.make_cv_splits) and OOF F1-max t*; the head's random_state is
--seed for every config. Three axes:

    share      --shares: the share of training units (polygons, farms, plots, points, and
               the blocks of the map-derived negatives) kept per source AND per class, so
               5 % keeps 5 % of the COLD-CI cocoa polygons, 5 % of the COLD-CI background
               polygons, 5 % of the forest blocks and so on (at least one unit per
               non-empty source and class); seeds --seeds. The draws are nested: per seed one
               random order of the units of each source and class, a share keeps its first
               round(share * n) units.
    px         --px-per-polygon: at share 1.0, at most k rows per unit, a random draw within
               the unit (never the first k: rows are stored in raster order); "all" keeps
               every row. Applies to the sources outside --px-skip-sources (default: the
               map-derived negatives, whose units are blocks, not polygons). Seeds
               --px-seeds; nested in k per seed.
    weighting  --weighting none|b1-shares at share 1.0, every row: b1-shares gives per-row
               sample weights so that each source's share of the total weight within its
               class equals its share in a reference composition; the weights have mean 1
               within each class and multiply with the balanced class weights inside the
               head (compass_models.balanced_row_weights, sklearn). The OOF t* maximises
               the F1 weighted with the same per-row weights (x2_transfer.select_threshold_f1,
               as the sweep's run_cv).

Training set-up (training_window.py): the base weighting, the reference shares and the
dropped training classes are the --run's (run_config.json; the no-mining set-up is
b1-shares with galamsey dropped). Every share and px config is fitted with the base
weighting: the run's per-row weights renormalised over the sources present in the subset
(cc.b1_share_weights on the kept rows, shares adjusted for the drop as in the sweep).
--reference-composition is only for an unweighted run (shares of its w_b1shares config).
Held-out classes of --drop-classes (default: the training drop) are dropped before the
sets (rq1_eval --drop-classes); the --results rq1_eval output must have dropped the same.

Share 1.0, px "all" and the run's weighting are the same config, "base" (all kept training
rows, the run's weighting), fitted once and the reference of the paired deltas
(delta_vs_base); the other weighting is config w_none (or w_b1shares for an unweighted
run). --with-b1 also scores the run's own models as config "all" (deltas delta_vs_all).
Heads default to xgb; a head without a concat model of the training window in --run is
refused. --run and --results are required (no defaults); --seed and the head seed must be
the run's (--allow-seed-override). Each config is
scored on the training window 2019-2021 and the forward window 2023-2025 (own t* and the
matched-area threshold at the reference share of the head from --results), on rq1_eval's
sets with the --seed draws, exactly as l_labels.py.

Writes <out>/ablation_result.json (entries: one per axis, value and seed, naming the config
that holds its numbers; configs: per config and head as in l_labels), ablation_summary.txt,
units_<config>_<head>_<window>.parquet, model_<config>_<head>.joblib (+ .meta.json),
cost_log.json. --resume reuses finished model files of an interrupted run, only when the
config_hash in their .meta.json matches (config_hash: rows, weights, head seed, cache).

Memory: X_w (the kept training-window rows of the cache, float32, rows x years x dims, read
through sweep.StackedRows from the memory-mapped stacks) stays in RAM for the whole run,
and each config with a row mask fits on its own copy X_w[mask]
(one config at a time, freed before the next); the folds of the CV copy their rows again
inside x2_transfer.fit_config (X[tr]). Peak about X_w plus one full-size subset plus one
training fold, i.e. up to ~2.8x X_w for the share-1.0 px configs. The copy stays: sklearn
and xgboost need a contiguous array per fit, so index views would be copied there anyway.

    uv run python scripts/l_ablation.py --write-reference data/results/b1_composition.json \\
        --cache <B1 cache .npz>
    uv run python scripts/l_ablation.py --run <run> --results <rq1_eval dir> --cache <cache> \\
        --aoi-sample <npz> --out data/results/C3a_ablation --heads xgb \\
        --drop-train-classes galamsey --drop-classes galamsey --n-jobs 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_cost  # noqa: E402
import compass_eval as ce  # noqa: E402
import rq1_eval  # noqa: E402
import training_window as tw  # noqa: E402
import x2_transfer as xt  # noqa: E402

OUT = REPO / "data/results/C3a_ablation"
CLASS_NAME = {1: "cocoa", 0: "background"}
MAP_SOURCES = ("forest", "worldcover")
BASE = "base"
WEIGHTINGS = ("none", "b1-shares")
T0 = time.time()
_log = xt._log


# ---------------------------------------------------------------------------- cache reading


def npz_member(path: Path, key: str) -> tuple[tuple[int, ...], np.dtype, bool, int] | None:
    """(shape, dtype, fortran_order, byte offset of the data in the file) of an npz member
    stored uncompressed (np.savez), read from the zip and .npy headers only; None when the
    member is compressed or holds Python objects."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(f"{key}.npy")
        if info.compress_type != zipfile.ZIP_STORED:
            return None
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"{path}: bad local zip header for {key}")
        n_name = int.from_bytes(local[26:28], "little")
        n_extra = int.from_bytes(local[28:30], "little")
        f.seek(info.header_offset + 30 + n_name + n_extra)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:  # 3.0 (utf-8 header), no public reader
            shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        offset = f.tell()
    if dtype.hasobject:
        return None
    return tuple(shape), dtype, bool(fortran), offset


def stack_rows(path: Path, key: str) -> int:
    """Row count of a (N, T, D) stack without reading it (falls back to loading it)."""
    hdr = npz_member(path, key)
    if hdr is not None:
        return int(hdr[0][0])
    with np.load(path, allow_pickle=True) as z:
        return int(z[key].shape[0])


def composition(sources: np.ndarray, units: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Rows and units per source within each class, and each source's share of its class's rows."""
    out: dict[str, Any] = {"rows": {}, "units": {}, "shares": {}}
    for c, cname in CLASS_NAME.items():
        m = y == c
        srcs, n = np.unique(sources[m], return_counts=True)
        rows = {str(s): int(k) for s, k in zip(srcs, n, strict=True)}
        out["rows"][cname] = rows
        out["units"][cname] = {s: len(np.unique(units[m & (sources == s)])) for s in rows}
        tot = sum(rows.values())
        out["shares"][cname] = {s: k / tot for s, k in rows.items()} if tot else {}
    return out


def reference_composition(cache: Path) -> dict[str, Any]:
    """The per-source composition of a cache's training rows (for --weighting b1-shares),
    from its units/sources arrays and the row count of cocoa_stack (header only when the
    cache is uncompressed); the embedding stacks are not loaded."""
    n_cocoa = stack_rows(cache, "cocoa_stack")
    with np.load(cache, allow_pickle=True) as z:
        units, sources = z["units"], z["sources"]
    y = np.zeros(len(sources), dtype=np.int8)
    y[:n_cocoa] = 1
    return {"cache": str(cache), "n_rows": len(sources), **composition(sources, units, y)}


# ---------------------------------------------------------------------------- subsets


class Units:
    """Integer codes of the training units: one code per (source, class, unit id)."""

    def __init__(self, units: np.ndarray, sources: np.ndarray, y: np.ndarray) -> None:
        _, u_code = np.unique(units, return_inverse=True)
        self.src_names, s_code = np.unique(sources, return_inverse=True)
        key = (s_code.astype(np.int64) * 2 + y) * (int(u_code.max(initial=0)) + 1) + u_code
        self.ukeys, self.code = np.unique(key, return_inverse=True)
        self.code = self.code.astype(np.int64)
        n_u = int(u_code.max(initial=0)) + 1
        sc = self.ukeys // n_u  # source * 2 + class, per unit code
        self.unit_source = self.src_names[sc // 2]
        self.unit_class = (sc % 2).astype(np.int8)
        self.n_rows = len(self.code)

    def strata(self) -> list[tuple[str, int, np.ndarray]]:
        """(source, class, unit codes) per non-empty source and class, in a fixed order."""
        out = []
        for s in self.src_names:
            for c in (1, 0):
                codes = np.flatnonzero((self.unit_source == s) & (self.unit_class == c))
                if len(codes):
                    out.append((str(s), c, codes))
        return out


def share_mask(u: Units, share: float, seed: int) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    """Rows of round(share * n) units (at least one) per source and class; nested in share
    for one seed (one random order of the units per stratum)."""
    if share >= 1.0:
        return np.ones(u.n_rows, bool), {}
    rng = np.random.default_rng([seed, 6])
    keep = np.zeros(len(u.ukeys), bool)
    kept: dict[str, dict[str, int]] = {}
    for s, c, codes in u.strata():
        order = rng.permutation(codes)
        k = max(1, round(share * len(codes)))
        keep[order[:k]] = True
        kept.setdefault(CLASS_NAME[c], {})[s] = int(k)
    return keep[u.code], kept


def px_mask(u: Units, k: int, seed: int, sources: np.ndarray, skip: set[str]) -> np.ndarray:
    """At most k rows per unit, a random draw within the unit (nested in k for one seed);
    rows of the sources in `skip` are all kept."""
    rng = np.random.default_rng([seed, 7])
    r = rng.random(u.n_rows)
    order = np.lexsort((r, u.code))
    code_sorted = u.code[order]
    start = np.r_[0, np.flatnonzero(np.diff(code_sorted)) + 1]
    run_len = np.diff(np.r_[start, len(order)])
    rank = np.arange(len(order)) - np.repeat(start, run_len)
    keep = np.empty(u.n_rows, bool)
    keep[order] = rank < k
    if skip:
        keep |= np.isin(sources, list(skip))
    return keep


# Moved to compass_common (shared with the sweep's --weighting b1-shares, C2 review item 11).
b1_share_weights = cc.b1_share_weights


def pct_name(share: float) -> str:
    v = round(100 * share, 4)
    return f"{v:g}".replace(".", "p")


# ---------------------------------------------------------------------------- configs


def build_configs(
    u: Units,
    y: np.ndarray,
    sources: np.ndarray,
    shares: list[float],
    seeds: list[int],
    px: list[int | None],
    px_seeds: list[int],
    px_skip: set[str],
    weightings: list[str],
    base_weighting: str = "none",
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Configs {name: {mask, weighting, meta}} (base first) and the entries (axis, value,
    seed, config). Masks are bool arrays over the training rows; mask None = every row.
    Every config but the other weighting is fitted with base_weighting (the run's); the
    weights follow from the mask in config_weights."""
    if base_weighting not in WEIGHTINGS:
        raise SystemExit(f"base weighting {base_weighting!r} unknown {WEIGHTINGS}")
    bw = base_weighting
    configs: dict[str, dict[str, Any]] = {
        BASE: {"mask": None, "weighting": bw, "meta": {"axis": "base", "weighting": bw}}
    }
    entries: list[dict[str, Any]] = []
    for sh in shares:
        for s in seeds:
            if sh >= 1.0:
                entries.append({"axis": "share", "value": sh, "seed": s, "config": BASE})
                continue
            name = f"share{pct_name(sh)}_s{s}"
            mask, kept = share_mask(u, sh, s)
            configs[name] = {
                "mask": mask,
                "weighting": bw,
                "meta": {
                    "axis": "share", "share": sh, "seed": s, "units_kept": kept, "weighting": bw
                },
            }  # fmt: skip
            entries.append({"axis": "share", "value": sh, "seed": s, "config": name})
    for k in px:
        for s in px_seeds:
            if k is None:
                entries.append({"axis": "px", "value": "all", "seed": s, "config": BASE})
                continue
            name = f"px{k}_s{s}"
            mask = px_mask(u, k, s, sources, px_skip)
            configs[name] = {
                "mask": mask,
                "weighting": bw,
                "meta": {
                    "axis": "px", "px_per_unit": k, "seed": s, "skip": sorted(px_skip),
                    "weighting": bw,
                },
            }  # fmt: skip
            entries.append({"axis": "px", "value": k, "seed": s, "config": name})
    for wname in weightings:
        if wname not in WEIGHTINGS:
            raise SystemExit(f"--weighting: unknown value {wname!r} {WEIGHTINGS}")
        if wname == bw:
            entries.append({"axis": "weighting", "value": wname, "seed": None, "config": BASE})
            continue
        name = "w_" + wname.replace("-", "")
        configs[name] = {
            "mask": None,
            "weighting": wname,
            "meta": {"axis": "weighting", "weighting": wname},
        }
        entries.append({"axis": "weighting", "value": wname, "seed": None, "config": name})
    return configs, entries


def config_weights(
    y: np.ndarray,
    sources: np.ndarray,
    mask: np.ndarray | None,
    weighting: str,
    ref_shares: dict[str, dict[str, float]] | None,
) -> np.ndarray | None:
    """Per-row weights of a config's rows: None for 'none'; for 'b1-shares' the reference
    shares renormalised over the sources present in the rows (cc.b1_share_weights), so the
    full set gets the sweep's weights and a subset the same source weights."""
    if weighting == "none":
        return None
    if ref_shares is None:
        raise SystemExit(
            "--weighting b1-shares needs reference shares: a b1-shares run, or "
            "--reference-composition for an unweighted run"
        )
    if mask is None:
        return b1_share_weights(y, sources, ref_shares)
    return b1_share_weights(y[mask], sources[mask], ref_shares)


def subset_info(
    mask: np.ndarray | None, y: np.ndarray, sources: np.ndarray, u: Units, groups: np.ndarray
) -> dict[str, Any]:
    m = np.ones(len(y), bool) if mask is None else mask
    return {
        "n_rows": int(m.sum()),
        "n_pos": int(y[m].sum()),
        "n_cells": len(np.unique(groups[m])),
        "composition": composition(sources[m], u.code[m], y[m]),
    }


def config_hash(
    name: str,
    head: str,
    seed: int,
    cfg: dict[str, Any],
    n_rows: int,
    cache: Path,
    train: list[int] | None = None,
    n_features: int | None = None,
    head_seed: int | None = None,
) -> str:
    """Identity of one fitted config, stored in its model's .meta.json and compared on
    --resume: config name, head, head seed, the config's meta (axis, share/px value and
    seed, weighting and reference shares), the row count, a digest of the row mask and of
    the per-row weights (cfg["weights"], over the config's rows), and the cache file name (not its directory, which differs between
    hosts). n_jobs is left out: it changes the threads, not the model."""
    h = hashlib.sha1()
    ident = {
        "config": name,
        "head": head,
        "seed": int(seed),
        "meta": cfg["meta"],
        "n_rows": int(n_rows),
        "cache": Path(cache).name,
        "train": train,
        "n_features": n_features,
        "head_seed": seed if head_seed is None else int(head_seed),
    }
    h.update(json.dumps(ce._jsonable(ident), sort_keys=True).encode())
    mask, w = cfg["mask"], cfg.get("weights")
    h.update(b"mask:" + (b"all" if mask is None else np.packbits(mask).tobytes()))
    h.update(b"w:" + (b"none" if w is None else np.ascontiguousarray(w, np.float64).tobytes()))
    return h.hexdigest()[:16]


def resume_model(
    out: Path, name: str, head: str, n_rows: int, chash: str
) -> tuple[Any, dict] | None:
    """A finished model_<name>_<head>.joblib with its meta (t*, cv) from an earlier run,
    reused only when its stored config_hash equals `chash` (same rows, weights, seed and
    cache); a model without a hash or with another one is refused."""
    path = out / f"model_{name}_{head}.joblib"
    meta_path = path.with_suffix(".meta.json")
    if not (path.is_file() and meta_path.is_file()):
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("n_rows") != n_rows:
        raise SystemExit(f"--resume: {meta_path} has {meta.get('n_rows')} rows, config {n_rows}")
    stored = meta.get("config_hash")
    if stored is None:
        raise SystemExit(
            f"--resume: {meta_path} has no config_hash (written before resume checks); "
            "delete it or use another --out"
        )
    if stored != chash:
        raise SystemExit(
            f"--resume: {meta_path} was fitted with another config (hash {stored}, now "
            f"{chash}: seed, weighting, rows or cache differ); delete it or use another --out"
        )
    info = {k: v for k, v in meta.items() if k not in ("config", "head")}
    return joblib.load(path), info


def write_config_hash(out: Path, name: str, head: str, chash: str) -> None:
    """Add config_hash to the .meta.json that x2_transfer.fit_config wrote."""
    meta_path = out / f"model_{name}_{head}.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["config_hash"] = chash
    meta_path.write_text(json.dumps(meta, indent=1))


def parse_px(arg: str) -> list[int | None]:
    return [None if v == "all" else int(v) for v in arg.split(",") if v]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, default=None, help=xt.RUN_HELP)
    ap.add_argument(
        "--results", type=Path, default=None, help=xt.RESULTS_HELP + " (not for --write-reference)"
    )
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--aoi-sample", type=Path, default=xt.AOI)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--heads", default="xgb")
    ap.add_argument(
        "--drop-train-classes",
        default=None,
        help="check only: must equal the run's dropped training classes (default: the run's)",
    )
    ap.add_argument(
        "--drop-classes",
        default=None,
        help="held-out classes dropped before the sets (rq1_eval names; default: the "
        "training drop; 'none' keeps every class)",
    )
    ap.add_argument("--shares", default="0.05,0.1,0.25,0.5,1.0")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--px-per-polygon", default="25,100,300,all")
    ap.add_argument("--px-seeds", default="0")
    ap.add_argument("--px-skip-sources", default=",".join(MAP_SOURCES))
    ap.add_argument("--weighting", default="none,b1-shares")
    ap.add_argument(
        "--reference-composition",
        type=Path,
        default=None,
        help="reference shares of the w_b1shares config of an unweighted run (a b1-shares "
        "run brings its own)",
    )
    ap.add_argument(
        "--write-reference",
        type=Path,
        default=None,
        help="write the per-source composition of --cache (or the run's cache) and exit",
    )
    ap.add_argument("--only", default="share,px,weighting")
    ap.add_argument("--with-b1", action="store_true", help="also score the run's own models")
    ap.add_argument("--n-jobs", type=int, default=-1, help="rf/xgb threads (-1: all cores)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="CV folds, draws, subsets; = the run's")
    ap.add_argument(
        "--head-seed", type=int, default=None, help="head random_state (default: the run's)"
    )
    ap.add_argument(
        "--allow-seed-override",
        action="store_true",
        help="fit with --seed/--head-seed other than the run's",
    )
    ap.add_argument("--chunk", type=int, default=200_000)
    args = ap.parse_args()
    if args.run is None and not (args.write_reference is not None and args.cache is not None):
        raise SystemExit("--run is required (no default): the sweep run of the set-up")

    if args.write_reference is not None:
        # Paths recorded on another host (run_config's dataset_cache) and the paths given
        # here both go through cc.remap_path, as the cache of a normal run does.
        args.write_reference = cc.remap_path(args.write_reference)
        cache = cc.remap_path(args.cache) or cc.remap_path(
            json.loads((args.run / "run_config.json").read_text())["dataset_cache"]
        )
        doc = reference_composition(cache)
        args.write_reference.parent.mkdir(parents=True, exist_ok=True)
        args.write_reference.write_text(json.dumps(doc, indent=1))
        _log(f"wrote {args.write_reference}: {doc['shares']}")
        return

    if args.results is None:
        raise SystemExit("--results is required (no default): the rq1_eval output of --run")
    heads = args.heads.split(",")
    axes = set(args.only.split(","))
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    cache = cc.remap_path(args.cache) or cc.remap_path(run_cfg["dataset_cache"])
    years = [int(y) for y in run_cfg["years"]]
    train = [int(y) for y in run_cfg["windows"][0].split("-")]
    train = list(range(train[0], train[-1] + 1))
    setup = tw.setup_from_run(run_cfg, args.drop_train_classes, cache)
    _, head_seed = tw.resolve_seeds(run_cfg, args.seed, args.head_seed, args.allow_seed_override)
    dropped = tw.eval_drop(args.drop_classes, setup)
    summary = json.loads((args.results / "rq1_eval_summary.json").read_text())
    tw.check_heads(args.run, heads, train, summary)
    tw.check_results_drop(summary, dropped, str(args.results))
    ref_shares = summary["reference_shares"]
    grid = float(ref_shares[heads[0]].get("grid", 0.01))
    ref_comp = None
    if args.reference_composition is not None:
        if setup.weighting != "none":
            raise SystemExit(
                "--reference-composition: the run is b1-shares weighted and brings its own "
                "reference shares (run_config weighting_reference_shares)"
            )
        ref_comp = json.loads(cc.remap_path(args.reference_composition).read_text())
    wants_b1 = "weighting" in axes and "b1-shares" in args.weighting.split(",")
    if wants_b1 and setup.weighting == "none" and ref_comp is None:
        raise SystemExit("--weighting b1-shares on an unweighted run needs --reference-composition")
    args.out.mkdir(parents=True, exist_ok=True)
    cost = compass_cost.CostLog(what="C3-a ablations", run=str(args.run), cache=str(cache))

    _log(f"Loading the training rows of the cache (years {train}, set-up {setup.record()}) ...")
    with cost.stage("load_training"):
        rows = tw.load_training_rows(cache, years, train, setup, args.chunk)
    X_w, units, sources, groups, y = rows.X, rows.units, rows.sources, rows.groups, rows.y
    rows.X = None  # X_w holds them; freed after the fits
    # the shares of b1-shares configs: the run's (adjusted for its drop), else the file's
    w_shares = rows.reference_shares or (ref_comp["shares"] if ref_comp else None)
    u = Units(units, sources, y)
    del units
    comp_all = composition(sources, u.code, y)
    _log(f"{len(y):,} rows, {len(u.ukeys):,} units; rows per source {comp_all['rows']}")

    configs, entries = build_configs(
        u,
        y,
        sources,
        [float(x) for x in args.shares.split(",")] if "share" in axes else [],
        [int(s) for s in args.seeds.split(",")],
        parse_px(args.px_per_polygon) if "px" in axes else [],
        [int(s) for s in args.px_seeds.split(",")],
        {s for s in args.px_skip_sources.split(",") if s},
        args.weighting.split(",") if "weighting" in axes else [],
        setup.weighting,
    )
    models: dict[str, dict] = {}
    for name, cfg in configs.items():
        mask = cfg["mask"]
        w = config_weights(y, sources, mask, cfg["weighting"], w_shares)
        cfg["weights"] = w
        info = subset_info(mask, y, sources, u, groups)
        _log(
            f"config {name}: {info['n_rows']:,} rows, {info['n_pos']:,} cocoa px, "
            f"{info['n_cells']:,} cells{', weighted' if w is not None else ''}"
        )
        if mask is None:
            X_c, y_c, g_c = X_w, y, groups
        else:
            X_c, y_c, g_c = X_w[mask], y[mask], groups[mask]
        for head in heads:
            chash = config_hash(
                name, head, args.seed, cfg, info["n_rows"], cache, train, X_w.shape[1],
                head_seed=head_seed,
            )  # fmt: skip
            done = (
                resume_model(args.out, name, head, info["n_rows"], chash) if args.resume else None
            )
            if done is not None:
                pipe, finfo = done
                _log(f"  [{name} {head}] resumed from {args.out}")
            else:
                pipe, finfo = xt.fit_config(
                    name, head, X_c, y_c, g_c, args.seed, cost, args.out, w, args.n_jobs,
                    head_seed=head_seed,
                )  # fmt: skip
                write_config_hash(args.out, name, head, chash)
                finfo = {**finfo, "config_hash": chash}
            models[f"{name}:{head}"] = {
                "pipe": pipe,
                "meta": {
                    **cfg["meta"],
                    **info,
                    **finfo,
                    "config": name,
                    "head": head,
                    "weight_mode": None if w is None else tw.RENORM,
                },
            }
        del X_c, y_c, g_c
        cfg["weights"] = None  # hashed; not kept for the whole run
    del X_w
    if args.with_b1:
        models.update(xt.b1_reference_models(args.run, args.results, heads, train, len(y)))

    _log("Loading the held-out arrays of the cache ...")
    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    class_drop = tw.drop_holdout(hold, dropped, args.chunk)
    sets, skipped, _ = rq1_eval.build_sets(hold, args.bootstrap, args.seed)
    aoi = rq1_eval.AoiSample(args.aoi_sample)
    result: dict[str, Any] = {
        **tw.provenance(rows, dropped, class_drop),
        "git_hash": xt._git_hash(),
        "b1_run": str(args.run),
        "cache": str(cache),
        "training_window": train,
        "windows": list(xt.WINDOWS),
        "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed},
        "head_seed": head_seed,
        "n_jobs": args.n_jobs,
        "composition": comp_all,
        "reference_composition": ref_comp,
        "weighting_shares": w_shares,
        "px_skip_sources": sorted(s for s in args.px_skip_sources.split(",") if s),
        "reference_shares": {h: ref_shares[h] for h in heads},
        "skipped_sets": skipped,
        "entries": entries,
        "configs": {},
    }
    result["configs"], evals = xt.score_configs(
        models, hold, sets, aoi, ref_shares, grid, cost, args.out, years, args.chunk
    )
    xt.add_deltas(result["configs"], evals, sets, reference=BASE)
    if args.with_b1:
        xt.add_deltas(result["configs"], evals, sets, reference="all")
    result["elapsed_s"] = time.time() - T0
    cost.write(args.out / "cost_log.json")
    (args.out / "ablation_result.json").write_text(json.dumps(ce._jsonable(result), indent=1))
    lines = [f"C3-a ablations: {len(configs)} configs, {len(entries)} entries, heads {heads}"]
    for e in entries:
        for head in heads:
            cres = result["configs"][f"{e['config']}:{head}"]
            for w in xt.WINDOWS:
                parts = []
                for sname in ("field_sets", "ghana", "coldci", "cssvd"):
                    s_ = cres["windows"][w]["sets"].get(sname)
                    if not s_:
                        continue
                    sm = s_["summary"]
                    lvl = sm.get("primary_level", "unit_vote")
                    op = sm["operating_points"]["own_t_star"][lvl]["point"]
                    auc = sm["threshold_free"]["pixel"]["point"].get("auroc")
                    parts.append(
                        f"{sname} AUROC {xt.fmt(auc)} R {xt.fmt(op.get('recall'))} "
                        f"FPR {xt.fmt(op.get('fpr'))}"
                    )
                tag = f"{e['axis']}={e['value']} s{e['seed']} ({e['config']}) {head}"
                lines.append(f"  {tag:40s} {w}: " + " | ".join(parts))
    (args.out / "ablation_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _log(f"wrote {args.out} ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()
