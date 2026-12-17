"""O2U: the operating threshold t_op of the U1 yearly-update models, scored on 2023-2025.

Plan 4f item 4: "For 2023-2025 maps use the U1 model's own t_op." This script applies the
O2 rule of operating_threshold.py, unchanged, to the refitted U1 configs of
u1_yearly_update.py and scores each config's saved model at it on the 2023-2025
held-out sets that U1 used.

The rule (operating_threshold.py, fixed 2026-11-05 before further test reads): on the
pixel OOF probabilities of the config, with its fit's row weights normalised within each
class,

    t_op = argmin_t [ (1 - pi) FPR_w(t) + pi FNR_w(t) ],  t on the 0.01 map grid,

ties to the higher t, pi from data/results/O2/pi.json (the Kalischek P >= 0.65 share on
the AOI sample, the same for every product). Sensitivity rows as there: Youden J (pi =
0.5) and the oracle thresholds (highest grid t with weighted OOF recall >= 90 %, 95 %);
the config's own t* (weighted OOF F1-max) next to them. operating_threshold's
weighted_rates / cost_threshold / operating_points / thresholds_of / check_line_up /
compact are imported, not reimplemented.

OOF input: the U1 OOF files (x2_transfer.save_oof: oof, y, weights, groups, fold, source,
t_star; in the U1 result folder under oof/<config>_xgb.npz) differ from
the oof_rerun files that operating_threshold.load_oof reads: no meta_json (so no
t_star_check) and the key "weights", not "weight". load_u1_oof reads only oof, y,
weights and t_star, and replaces the t_star_check by a recomputation: t* =
x2_transfer.select_threshold_f1(oof, y, weights) must equal the file's t_star, the model's
.meta.json t_star and u1_result.json's t_star of the config (|diff| <= 1e-9), and the
row count must equal the config's n_rows, else it refuses.

Held-out sets: rebuilt as u1_yearly_update.main did, with its functions: the cache of
u1_result.json (resolved on this host: cc.remap_path, else the copy of the same file name
under the data_paths key rebuild_cache_dir), rq1_eval.load_holdout with the G run's years, tw.drop_holdout with
u1_result's drop classes, rq1_eval.build_sets with u1_result's bootstrap and seed, and,
for the map_derived_h<share> sets, u1.hansen_eval_sets on u1.unit_block_shares over
u1_result's Hansen loss years. The block shares are computed on the held-out forest and
WorldCover units only (U1 also passed the training units; a block's share depends on
its block alone, and the line-up check below confirms it). The models are scored on the
target window with rq1_eval.predict and compass_eval.evaluate as x2_transfer.score_configs
does, with its on_eval hooks (u1.add_fpr_at_recall, u1.add_background_fpr), at own_t_star,
matched_area (the threshold U1 recorded; no AOI sample is read, no mapped share) plus t_op
and the sensitivity thresholds.

Line-up check (as operating_threshold eval): per config and set, the own_t_star
threshold, the bootstrap fingerprint and the own-t* site point (recall, FPR at the
primary unit level) must equal u1_result.json, else the script refuses. This shows the
rebuilt held-out sets are the published U1 sets.

Writes data/results/O2U/<e>/t_op_<config>.json (operating_threshold t-op shape), eval.json
(per config and set: site and pixel recall/FPR at every threshold, background-class
FPR, site FPR at 90/95 % recall, provenance: git hash, inputs with sizes, pi,
settings) and summary.txt.

    OMP_NUM_THREADS=4 nice -n 19 ionice -c3 uv run python scripts/u1_operating.py \\
        --product olmo --n-jobs 4
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import operating_threshold as ot  # noqa: E402

T0 = time.time()
U1_ROOT = cc.RESULTS_ROOT / "h200_u1"
# copies of the U1 dataset caches, one folder per product (default: the dataset cache root)
REBUILD = cc.DATA_PATHS.get("rebuild_cache_dir") or cc.DATASET_CACHE_ROOT or REPO / "data/cache"
G_RUNS = cc.RESULTS_ROOT / "h200_gh/runs"
PI = cc.RESULTS_ROOT / "O2/pi.json"
OUT = cc.RESULTS_ROOT / "O2U"
CONFIGS = "update_100_s0,update_25_s0,update_25_s1,update_25_s2,reembed_0"
SETS = "field_sets,coldci,ghana,map_derived_h10"
HEAD = "xgb"
T_TOL = 1e-9


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


def rss_gib() -> tuple[float | None, float | None]:
    """(VmRSS, VmHWM) of this process in GiB."""
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) / 2**20
    except OSError:
        pass
    return out.get("VmRSS"), out.get("VmHWM")


def file_info(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {"path": str(path), "size": st.st_size, "mtime": st.st_mtime}


# --------------------------------------------------------------------------------------
# configs and OOF files
# --------------------------------------------------------------------------------------
def u1_config(u1_doc: dict, config: str, head: str = HEAD) -> dict[str, Any]:
    """The config's block of u1_result.json; refuses a config U1 skipped or never ran."""
    key = f"{config}:{head}"
    skipped = u1_doc.get("skipped_configs") or {}
    if key in skipped or config in skipped:
        raise SystemExit(f"{key}: skipped in U1 ({skipped.get(key) or skipped.get(config)})")
    cfg = (u1_doc.get("configs") or {}).get(key)
    if cfg is None:
        raise SystemExit(f"{key} not in u1_result.json configs")
    if cfg.get("arm") in ("gh", "target_only") or cfg.get("cv") is None:
        raise SystemExit(f"{key}: a reference model, not a refitted U1 config (no OOF)")
    return cfg


def load_u1_oof(
    path: Path, t_star_ref: list[tuple[str, float]], n_rows: int | None = None
) -> dict[str, Any]:
    """oof, y, weights (None when the fit was unweighted) and t_star of a U1 OOF file
    (x2_transfer.save_oof), without groups and source. The file has no t_star_check, so
    t* is recomputed (x2_transfer.select_threshold_f1 on oof, y, weights) and must equal
    the file's t_star and every (name, value) in t_star_ref; n_rows, when given, must
    equal the row count. Returns the arrays and the check record."""
    import x2_transfer as xt

    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in ("oof", "y", "weights", "t_star") if k not in z.files]
        if missing:
            raise SystemExit(f"{path}: not a U1 OOF file (no {missing})")
        oof = z["oof"]
        y = z["y"]
        w = z["weights"]
        t_file = float(z["t_star"])
    w = None if w.size == 0 else w
    if len(oof) != len(y) or (w is not None and len(w) != len(y)):
        raise SystemExit(f"{path}: oof, y and weights differ in length")
    if n_rows is not None and len(y) != n_rows:
        raise SystemExit(f"{path}: {len(y):,} rows, the config has {n_rows:,}")
    if np.isnan(oof).any():
        raise SystemExit(f"{path}: NaN OOF probabilities (rows outside every test fold)")
    t_re = xt.select_threshold_f1(oof, y, w)
    ref = [("oof file t_star", t_file), *t_star_ref]
    diffs = {name: abs(t_re - float(v)) for name, v in ref}
    check = {
        "status": "passed" if max(diffs.values()) <= T_TOL else "refused",
        "how": "t* recomputed (x2_transfer.select_threshold_f1 on oof, y, weights) against "
        "the OOF file, the model meta and u1_result.json (the U1 OOF files carry no "
        "t_star_check)",
        "t_star_recomputed": t_re,
        "t_star_ref": {name: float(v) for name, v in ref},
        "max_abs_diff": max(diffs.values()),
        "tolerance": T_TOL,
    }
    if check["status"] != "passed":
        raise SystemExit(f"{path}: t* check refused: recomputed {t_re!r}, {check['t_star_ref']}")
    return {"oof": oof, "y": y, "weight": w, "t_star": t_file, "check": check}


def t_op_doc(
    product: str, config: str, oof_path: Path, d: dict, pi: float, pi_path: Path, pi_doc: dict,
    model_meta: Path, sha256: str | None,
) -> dict[str, Any]:  # fmt: skip
    """operating_threshold t-op JSON for one U1 config."""
    res = ot.operating_points(d["oof"], d["y"], d["weight"], pi, d["t_star"])
    return {
        "product": product,
        "pi": pi,
        "pi_source": str(pi_path),
        "pi_doc": {k: pi_doc.get(k) for k in ("n_sample", "n_valid", "aoi_sample_sha256")},
        "oof": str(oof_path),
        "oof_size": oof_path.stat().st_size,
        "oof_sha256": sha256,
        "oof_t_star_check": d["check"],
        "run": str(model_meta.parent),
        "config_key": f"{config}:{HEAD}",
        "model_meta": str(model_meta),
        "n_rows": len(d["y"]),
        "grid_step": ot.GRID_STEP,
        "weights": "the U1 fit's row weights (renorm_by_source), normalised within each class"
        if d["weight"] is not None
        else "unweighted",
        **res,
        "git_hash": ot._git_hash(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# --------------------------------------------------------------------------------------
# held-out sets
# --------------------------------------------------------------------------------------
def resolve_cache(recorded: str, product: str, override: Path | None) -> Path:
    """The U1 cache on this host: --cache (same file name), cc.remap_path, or the
    <rebuild_cache_dir>/<product> copy of the same file name."""
    name = Path(recorded).name
    cands = (
        [override] if override is not None else [cc.remap_path(recorded), REBUILD / product / name]
    )
    for c in cands:
        if c is not None and c.is_file():
            if c.name != name:
                raise SystemExit(f"cache {c} is not the U1 cache {name}")
            return c
    raise SystemExit(f"U1 cache {name} not found (tried {[str(c) for c in cands]})")


def line_up(
    ev_summary: dict, ref_sets: dict, sname: str, thr: dict, ref_thr: dict, where: str
) -> None:
    """Refuse unless the set is in u1_result.json, the window's own t* (thr) equals the
    config's fitted t* (ref_thr, from the CV, also checked against the OOF recompute), and the
    bootstrap fingerprint and own-t* site point match (operating_threshold.check_line_up)."""
    if sname not in ref_sets:
        raise SystemExit(f"{where}: set {sname} not in u1_result.json; it cannot be lined up")
    if abs(float(thr["own_t_star"]) - float(ref_thr["own_t_star"])) > T_TOL:
        raise SystemExit(
            f"{where}: own t* {thr['own_t_star']} differs from u1_result {ref_thr['own_t_star']}"
        )
    ot.check_line_up(ev_summary, ref_sets[sname]["summary"], where)


def build_heldout(u1_doc: dict, cache: Path, years: list[int], sets_wanted: list[str],
                  chunk: int) -> tuple[Any, dict, dict]:  # fmt: skip
    """rq1_eval held-out arrays and U1's sets (with the map_derived_h<share> sets)."""
    import rq1_eval
    import training_window as tw
    import u1_yearly_update as u1

    hold = rq1_eval.load_holdout(cache, years, chunk)
    dropped = list((u1_doc.get("data_paths") or {}).get("drop_classes") or [])
    class_drop = tw.drop_holdout(hold, dropped, chunk)
    bs = u1_doc["bootstrap"]
    all_sets, skipped, _ = rq1_eval.build_sets(hold, int(bs["n_draws"]), int(bs["seed"]))
    sets = {k: v for k, v in all_sets.items() if k in sets_wanted}
    hf = u1_doc.get("hansen_filter") or {}
    h_wanted = [s for s in sets_wanted if s.startswith("map_derived_h")]
    rec: dict[str, Any] = {"mode": hf.get("mode")}
    if h_wanted:
        if hf.get("mode") != "block":
            raise SystemExit(f"U1 Hansen mode {hf.get('mode')!r}: only block mode is rebuilt")
        first, last = (int(x) for x in hf["loss_years"])
        shares_wanted = [int(s.removeprefix("map_derived_h")) / 100 for s in h_wanted]
        units = np.concatenate([np.asarray(hold.meta[k]["units"]).astype(str)
                                for k in u1.HANSEN_HOLDOUT if k in hold.meta])  # fmt: skip
        block_shares = u1.unit_block_shares(units, first, last)
        h_sets, h_rec = u1.hansen_eval_sets(
            hold, block_shares, shares_wanted, int(bs["n_draws"]), int(bs["seed"])
        )
        sets.update({k: v for k, v in h_sets.items() if k in h_wanted})
        rec |= {"loss_years": [first, last], "eval_shares": shares_wanted, "heldout": h_rec,
                "n_blocks": len(block_shares)}  # fmt: skip
    if missing := [s for s in sets_wanted if s not in sets]:
        raise SystemExit(f"sets {missing} not built (skipped: {skipped})")
    info = {"drop_classes": dropped, "class_drop": class_drop, "skipped_sets": skipped,
            "hansen": rec}  # fmt: skip
    return hold, sets, info


def score_config(pipe: Any, hold: Any, sets: dict, years: list[int], wname: str, thr: dict,
                 targets: list[float], chunk: int) -> dict[str, Any]:  # fmt: skip
    """Evaluations per set at thr, as x2_transfer.score_configs with U1's on_eval."""
    import compass_eval as ce
    import rq1_eval
    import u1_yearly_update as u1

    a, b = (int(x) for x in wname.split("-"))
    inp = rq1_eval.window_input(list(range(a, b + 1)))
    used = {k for s in sets.values() for k in s.keys}
    comps = [k for k in rq1_eval.COMPONENTS if k in hold.X and k in used]
    pb = {k: rq1_eval.predict(pipe, hold.X[k], years, inp, chunk) for k in comps}
    out = {}
    for sname, s in sets.items():
        p = np.concatenate([pb[k] for k in s.keys])
        if getattr(s, "pixel_mask", None) is not None:
            p = p[s.pixel_mask]
        ev = ce.evaluate(s.es, p, s.draws, thr, mean_primary_sources=rq1_eval.MEAN_PRIMARY_SOURCES,
                         wilson=s.small_set)  # fmt: skip
        u1.add_fpr_at_recall(ev, s, p, targets)
        u1.add_background_fpr(ev, s)
        out[sname] = ev
    return out


def set_row(ev: Any, ops: list[str]) -> dict[str, Any]:
    sm = ev.summary
    return {
        "summary": ot.compact(sm, ops),
        "threshold_free": sm.get("threshold_free"),
        "fpr_at_recall": sm.get("fpr_at_recall"),
        "fpr_by_background_class": sm.get("fpr_by_background_class"),
        "composition": sm.get("composition"),
        "bootstrap": sm["bootstrap"],
    }


def fmt(v: Any) -> str:
    return "  -  " if v is None else f"{v:.3f}"


def summary_lines(product: str, t_ops: dict, ev_out: dict, wname: str) -> list[str]:
    lines = [f"O2U {product}: t_op of the U1 configs (pi rule) and their {wname} held-out "
             "scores; site = primary unit level, px = pixel; R = recall, FPR"]  # fmt: skip
    for cfg, td in t_ops.items():
        s = td["sensitivity"]
        lines.append(
            f"{cfg}: t_op {td['t_op']['threshold']:.2f} (OOF recall_w {td['t_op']['recall_w']:.4f}, "
            f"fpr_w {td['t_op']['fpr_w']:.4f}); own t* {td['own_t_star']['threshold']:.4f}; "
            f"Youden {s['youden_j']['threshold']}, R90 {s['oof_recall_90']['threshold']}, "
            f"R95 {s['oof_recall_95']['threshold']}"
        )
        for sname, row in ev_out[cfg]["sets"].items():
            sm = row["summary"]
            lvl = sm["primary_level"]
            neg_only = sname.startswith("map_derived")  # forest/WorldCover: no cocoa
            rfmt = (lambda v: " n/a ") if neg_only else fmt
            parts = []
            for op in ("own_t_star", "t_op", "youden_j", "oof_recall_90", "oof_recall_95"):
                if op not in sm:
                    continue
                o = sm[op]
                parts.append(
                    f"{op} {o['threshold']:.3f}: site R {rfmt(o[lvl]['recall']['point'])} "
                    f"FPR {fmt(o[lvl]['fpr']['point'])} px R {rfmt(o['pixel']['recall']['point'])} "
                    f"FPR {fmt(o['pixel']['fpr']['point'])}"
                )
            lines.append(f"  {sname:16s} " + " | ".join(parts))
        lines.append(f"  line-up with u1_result.json: {ev_out[cfg]['line_up']}")
    return lines


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", required=True, help="aef, tessera or olmo")
    ap.add_argument("--u1", type=Path, default=None, help="default <results_root>/h200_u1/U1_<e>")
    ap.add_argument("--oof-dir", type=Path, default=None, help="default <--u1>/oof")
    ap.add_argument("--run", type=Path, default=None,
                    help="the G run folder (years); default h200_gh/runs/<e>/<U1 g_run name>")  # fmt: skip
    ap.add_argument("--cache", type=Path, default=None, help="override (same file name)")
    ap.add_argument("--pi", type=Path, default=PI)
    ap.add_argument("--configs", default=CONFIGS)
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--n-jobs", type=int, default=4, help="xgboost predict threads")
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--no-sha256", action="store_true", help="skip the OOF sha256 (tests)")
    ap.add_argument("--t-op-only", action="store_true", help="stop after the t_op files")
    ap.add_argument("--out", type=Path, default=None, help="default data/results/O2U/<e>")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import joblib

    args = parse_args(argv)
    e = args.product
    u1_dir = args.u1 or U1_ROOT / f"U1_{e}"
    oof_dir = args.oof_dir or u1_dir / "oof"
    out = args.out or OUT / e
    u1_path = u1_dir / "u1_result.json"
    u1_doc = json.loads(u1_path.read_text())
    wname = u1_doc["target_window"]
    configs = [c for c in args.configs.split(",") if c]
    sets_wanted = [s for s in args.sets.split(",") if s]
    targets = [float(t) for t in u1_doc.get("recall_targets") or [0.9, 0.95]]
    pi_doc = json.loads(args.pi.read_text())
    pi = float(pi_doc["pi"])
    out.mkdir(parents=True, exist_ok=True)
    cfgs = {c: u1_config(u1_doc, c) for c in configs}
    inputs: dict[str, Any] = {"u1_result": file_info(u1_path), "pi": file_info(args.pi)}

    # (1) t_op per config from its OOF file
    t_ops: dict[str, dict] = {}
    for c in configs:
        cfg = cfgs[c]
        mm = u1_dir / f"model_{c}_{HEAD}.meta.json"
        meta = json.loads(mm.read_text())
        oof_path = oof_dir / f"{c}_{HEAD}.npz"
        _log(f"{c}: reading {oof_path} ({oof_path.stat().st_size / 2**30:.1f} GiB)")
        d = load_u1_oof(oof_path, [("model meta t_star", meta["t_star"]),
                                   ("u1_result t_star", cfg["t_star"])], int(cfg["n_rows"]))  # fmt: skip
        sha = None if args.no_sha256 else ot.file_sha256(oof_path)
        doc = t_op_doc(e, c, oof_path, d, pi, args.pi, pi_doc, mm, sha)
        del d
        (out / f"t_op_{c}.json").write_text(json.dumps(doc, indent=1) + "\n")
        t_ops[c] = doc
        inputs[f"oof:{c}"] = file_info(oof_path)
        _log(
            f"{c}: t_op {doc['t_op']['threshold']:.2f} (recall_w {doc['t_op']['recall_w']:.4f}, "
            f"fpr_w {doc['t_op']['fpr_w']:.4f}); t* {doc['own_t_star']['threshold']:.4f}; "
            f"RSS {rss_gib()[0]:.1f} GiB"
        )
    if args.t_op_only:
        return

    # (2) U1's held-out sets
    run = args.run or G_RUNS / e / Path(u1_doc["g_run"]).name
    run_cfg = json.loads((run / "run_config.json").read_text())
    years = [int(y) for y in run_cfg["years"]]
    cache = resolve_cache(u1_doc["cache"], e, args.cache)
    if Path(run_cfg["dataset_cache"]).name != cache.name:
        raise SystemExit(f"{run}: dataset_cache {run_cfg['dataset_cache']} is not {cache.name}")
    inputs |= {"run_config": file_info(run / "run_config.json"), "cache": file_info(cache)}
    _log(f"held-out arrays of {cache} (years {years})")
    hold, sets, hinfo = build_heldout(u1_doc, cache, years, sets_wanted, args.chunk)
    _log(f"sets {sorted(sets)}; RSS {rss_gib()[0]:.1f} GiB")

    # (3) score each saved model; (4) line-up with u1_result.json
    ev_out: dict[str, Any] = {}
    for c in configs:
        cfg = cfgs[c]
        ref_w = cfg["windows"][wname]
        thr = {k: float(v) for k, v in ref_w["thresholds"].items() if v is not None}
        thr |= ot.thresholds_of(t_ops[c])
        mp = u1_dir / f"model_{c}_{HEAD}.joblib"
        pipe = joblib.load(mp)
        clf = pipe.named_steps["clf"] if hasattr(pipe, "named_steps") else pipe
        clf.set_params(n_jobs=args.n_jobs)
        inputs[f"model:{c}"] = file_info(mp)
        _log(f"{c}: scoring {mp.name} at {thr}")
        evs = score_config(pipe, hold, sets, years, wname, thr, targets, args.chunk)
        rows = {}
        for sname, ev in evs.items():
            line_up(
                ev.summary, ref_w["sets"], sname, thr, {"own_t_star": cfg["t_star"]}, f"{c}/{sname}"
            )
            rows[sname] = set_row(ev, list(thr))
            o = rows[sname]["summary"]["t_op"]
            lvl = rows[sname]["summary"]["primary_level"]
            _log(f"  {sname}: t_op {thr['t_op']:.2f} site R {fmt(o[lvl]['recall']['point'])} "
                 f"FPR {fmt(o[lvl]['fpr']['point'])}; px R {fmt(o['pixel']['recall']['point'])} "
                 f"FPR {fmt(o['pixel']['fpr']['point'])}")  # fmt: skip
        ev_out[c] = {
            "thresholds": thr,
            "t_op_file": str(out / f"t_op_{c}.json"),
            "model": str(mp),
            "line_up": "passed (own t*, bootstrap fingerprint and own-t* site point equal "
            "u1_result.json for every set)",
            "sets": rows,
        }
        del pipe, evs
        _log(f"{c}: done; RSS {rss_gib()[0]:.1f} GiB, peak {rss_gib()[1]:.1f} GiB")

    import compass_eval as ce

    doc = {
        "what": "O2U: t_op (O2 rule, pi from pi.json) of the U1 yearly-update configs and "
        f"their {wname} held-out scores (plan 4f item 4: the U1 model's own t_op)",
        "product": e,
        "pi": pi,
        "target_window": wname,
        "u1_dir": str(u1_dir),
        "oof_dir": str(oof_dir),
        "g_run": str(run),
        "cache": str(cache),
        "cache_recorded": u1_doc["cache"],
        "years": years,
        "bootstrap": u1_doc["bootstrap"],
        "recall_targets": targets,
        "sets": sets_wanted,
        "heldout": hinfo,
        "deviations": [
            "U1 OOF files have no meta_json/t_star_check: t* recomputed and matched instead",
            "Hansen block shares computed on the held-out units only (per-block values)",
            "matched_area threshold taken from u1_result.json; no mapped share computed",
        ],
        "inputs": inputs,
        "configs": ev_out,
        "git_hash": ot._git_hash(),
        "host": platform.node(),
        "peak_rss_gib": rss_gib()[1],
        "elapsed_s": time.time() - T0,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "eval.json").write_text(json.dumps(ce._jsonable(doc), indent=1) + "\n")
    lines = summary_lines(e, t_ops, ev_out, wname)
    lines.append(f"peak RSS {rss_gib()[1]:.1f} GiB, {time.time() - T0:.0f} s, git {ot._git_hash()}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _log(f"wrote {out}")


if __name__ == "__main__":
    main()
