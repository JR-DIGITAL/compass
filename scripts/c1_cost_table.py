"""C1: compute cost of the pipeline from the I8 cost logs of B1 and C2 and the B1 sweep log
(spec rq4_labels.C1, table tab:rq4-cost).

Lines of the table, all measured on one machine (host and core count from the cost logs):

    * embedding acquisition: volume of the AEF tile set from data/results/aef_manifest.json
      and the download wall-clock of the 2019 tiles (the only year fetched on this machine,
      per-file times in the deltabit download log), extrapolated to the full set at the
      measured rate; embedding inference itself is upstream and amortised (footnote)
    * training-set build: the B1 sweep's "Building wide dataset" to "Cached wide dataset"
    * fit per head (window model and pooled single-year model): grouped five-fold CV plus
      the final fit, from the sweep log timestamps (start = the line before the head's first
      fold line, end = its "Model saved" line); the MLP trains on the GPU, the others on CPU
    * held-out prediction per head: rq1_eval's cost log (predict_<head> stages)
    * full-AOI map per job: scripts/c2_maps.py cost logs (predict and write stages)
    * comparators as the papers state them (quotes and sources kept in the result file):
      Kalischek et al. 2023 (ten replicas, "slightly more than five days" each, GPU not
      named) and Orlowski et al. 2026b (five models per input for four inputs, 20 models, plus
      one S2_4b model; up to 80 epochs with early stopping, no compute figure). The v2 paper
      tables (paper_tables_v2.py) read COMPARATORS from this module, not from cost.json.

Several products and hosts (the G set-up: dataset build with --build-only on the workstation, fits
with --fit-only on the server, LR/RF merged from a second fit run):

    --sweep-log PRODUCT:HOST:PATH   repeatable; the build and the fits of one product may
                                    come from several logs (a fit-only log has no build
                                    markers, a build-only log no fits); the build may come
                                    from one log only, and a config key from one log only
    --eval-cost PRODUCT:PATH        repeatable; rq1_eval's cost_log.json (host inside)
    --maps PRODUCT:DIR              repeatable; the c2_maps.py job folders of MAP_JOBS that
                                    exist under DIR (at least one; all of them for the main product)
    --no-main-maps                  the main product has no maps on this set-up (G: AEF):
                                    "maps" stays empty and the tables print n/a
    --main-maps-windows-only        the main product's maps are the two window jobs only
                                    (G3: AEF, as for TESSERA and OlmoEarth; paper_tables_v2
                                    reads only these, the old rq1_paper_tables table needs all four)
    --stage-cost PRODUCT:LABEL:PATH repeatable; any other compass_cost cost_log.json (e.g.
                                    the U1 yearly update), summed per stage kind (the stage
                                    name up to its first ':')
    --reported PATH                 JSON list of costs copied from a status log when the log
                                    itself is not on this host (server fit logs): objects with
                                    product, host, what, wall_s and source (peak_rss and
                                    peak_rss_unit optional, unit as the log states it, GiB
                                    by default); kept apart from the parsed numbers

The old one-product form (a bare PATH or DIR, product "aef", host of the eval cost log)
still works (bare --sweep-log paths fill the B1 --eval-cost and --maps when not given). cost.json keeps the first product (aef when given) under "sweep", "eval",
"maps" for rq1_paper_tables.py and adds "products" (one block per product with the host of
every stage); cost.md adds one summary row per product with the hosts.

    uv run python scripts/c1_cost_table.py \\
        --sweep-log aef:workstation:data/ops/c3x_aef_build.log \\
        --sweep-log aef:server:data/ops/g_aef_fit.log --eval-cost aef:GH_aef/cost_log.json \\
        --maps aef:data/maps --out data/results/C1_cost_G
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

SWEEP_LOG = REPO / "data/results/B1_aef/sweep_20261011_091358.log"
EVAL_COST = REPO / "data/results/B1_aef/cost_log.json"
MAPS = REPO / "data/maps"
MAP_JOBS = ("window_2019-2021", "window_2023-2025", "year_2024", "year_2025")
MANIFEST = REPO / "data/results/aef_manifest.json"
DOWNLOAD_LOG = REPO / "data/results/C1_cost/download_aef_2019.txt"
OUT = REPO / "data/results/C1_cost"
HEADS = ("lr", "rf", "xgb", "mlp")

COMPARATORS = {
    "kalischek2023cocoa": {
        "what": "ten replicas of one network, each trained for 500 epochs of 40,000 iterations",
        "runs": 10,
        "days_per_run": 5,
        "days_qualifier": "slightly more than",
        "train_hours_lower_bound": 10 * 5 * 24,  # derived: runs x days x 24, not a GPU-hour figure
        "gpu": "not named ('our high-performance computing infrastructure'); no GPU-hours reported",
        "quotes": [
            "On our high-performance computing infrastructure, one training run took slightly "
            "more than five days.",
            "Ten replicas of the neural network just described were trained independently on "
            "the same dataset, with different random initializations and different (random) "
            "batches.",
            "The network is trained for 500 epochs, with each epoch consisting of 40,000 "
            "iterations, using the Adam optimizer with a base learning rate of 10-5.",
        ],
        "source": "Methods, https://doi.org/10.1038/s43016-023-00751-8 (read 2026-10-12)",
    },
    "orlowski2026submetre": {
        "what": "U-Net (EfficientNet-B5 encoder), an ensemble of five models per EO input "
        "(VHR, S2, TESSERA, AEF: 20 models) plus one further S2 model on four bands (S2_4b), "
        "batch 16, at most 80 epochs with early stopping",
        "models": 20,  # 4 inputs x 5 (pp. 13-14); the extra S2_4b model is not counted here
        "max_epochs": 80,
        "gpu_hours": None,
        "gpu": "not reported",
        "quotes": [
            "For each EO input, an ensemble of five models was trained using identical network "
            "architectures but different random initialisations, data augmentation "
            "realisations, and batch sampling.",
            "Models were trained using a batch size of 16, a learning rate of 1 x 10-3, and a "
            "maximum of 80 epochs with early stopping based on validation loss using a "
            "patience of five epochs.",
            "To assess this hypothesis, an additional S2 model (S2_4b) was trained using only "
            "the four spectral bands which were also available in the Pléiades imagery (red, "
            "green, blue, and near-infrared).",
        ],
        "source": "Section 2.5.2, pp. 13-14, arXiv:2607.08945 (read 2026-10-12; model count "
        "corrected to 20 on 2026-11-17); no GPU or wall-clock figure in the paper",
    },
}

TS = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\]")


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def rel(path: Path) -> str:
    """Path relative to the repo when inside it, else as given."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def parse_gnu_time(lines: list[str]) -> dict | None:
    """The /usr/bin/time -v block at the end of a log (the server fit logs): whole-process
    wall-clock, CPU seconds (user + system) and maximum RSS; None when the log has none."""
    vals: dict[str, str] = {}
    for ln in lines:
        k, sep, v = ln.strip().rpartition(": ")
        if sep and k in (
            "User time (seconds)",
            "System time (seconds)",
            "Elapsed (wall clock) time (h:mm:ss or m:ss)",
            "Maximum resident set size (kbytes)",
            "Exit status",
        ):
            vals[k] = v.strip()
    wall = vals.get("Elapsed (wall clock) time (h:mm:ss or m:ss)")
    if wall is None:
        return None
    secs = 0.0
    for part in wall.split(":"):
        secs = secs * 60 + float(part)
    return {
        "wall_s": secs,
        "cpu_s": float(vals.get("User time (seconds)", 0))
        + float(vals.get("System time (seconds)", 0)),
        "max_rss_gib": int(vals["Maximum resident set size (kbytes)"]) / 1024**2
        if "Maximum resident set size (kbytes)" in vals
        else None,
        "exit_status": int(vals["Exit status"]) if "Exit status" in vals else None,
    }


def parse_sweep(path: Path, require_build: bool = True) -> dict:
    """Wall-clock of the dataset build and of every head's fit, from the log timestamps.
    Times are HH:MM:SS; a day roll-over is handled by monotone accumulation. With
    require_build=False a log without the build markers (a --fit-only run) gives
    build_wall_s None."""
    lines = path.read_text().splitlines()
    stamps: list[float | None] = []
    day = 0
    last = -1.0
    for ln in lines:
        m = TS.match(ln)
        if not m:
            stamps.append(None)
            continue
        s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        if s < last - 1:  # crossed midnight
            day += 1
        last = s
        stamps.append(day * 86400 + s)

    def stamp_at(i: int) -> float:
        j = i
        while j >= 0 and stamps[j] is None:
            j -= 1
        if j < 0:
            raise SystemExit(f"{path}: no timestamp before line {i + 1}")
        return stamps[j]

    build_start = build_end = None
    fits: dict[str, dict] = {}
    fold_n: dict[str, int] = defaultdict(int)
    for i, ln in enumerate(lines):
        if "Building wide dataset" in ln and build_start is None:
            build_start = stamp_at(i)
        elif "Cached wide dataset" in ln and build_end is None:
            build_end = stamp_at(i)
        m = re.search(r"\[([^\]]+)\] fold (\d+): .* n=([\d,]+)", ln)
        if m:
            cfg = m[1]
            fits.setdefault(cfg, {"start": stamp_at(i - 1)})
            fold_n[cfg] += int(m[3].replace(",", ""))
        m = re.search(r"Model saved to .*/model_([^/]+)\.joblib", ln)
        if m:
            cfg = m[1]
            if cfg not in fits:
                raise SystemExit(f"{path}: model {cfg} saved without CV folds")
            fits[cfg]["end"] = stamp_at(i)
    if (build_start is None or build_end is None) and require_build:
        raise SystemExit(f"{path}: dataset build markers not found")
    has_build = build_start is not None and build_end is not None
    first = next(s for s in stamps if s is not None)
    last_ts = next(s for s in reversed(stamps) if s is not None)
    out = {
        "log": rel(path),
        "build_wall_s": build_end - build_start if has_build else None,
        "sweep_wall_s": last_ts - first,
        "process": parse_gnu_time(lines),
        "fits": {},
    }
    for cfg, f in fits.items():
        if "end" not in f:
            raise SystemExit(f"{path}: no 'Model saved' line for {cfg}")
        mode = "pooled" if "_pooled" in cfg else "concat"
        parts = cfg.split("_")
        head = parts[-1] if parts[-1] in HEADS else "lr"  # "2019-2021[_pooled]" is lr
        out["fits"][cfg] = {
            "mode": mode,
            "head": head,
            "wall_s": f["end"] - f["start"],
            "n_train_rows": fold_n[cfg],
        }
    return out


def eval_cost(path: Path) -> dict:
    d = json.loads(path.read_text())
    per = defaultdict(
        lambda: {"n_stages": 0, "wall_s": 0.0, "cpu_s": 0.0, "n_pixels": 0, "peak_rss_mib": 0.0}
    )
    for s in d["stages"]:
        head = s["name"].removeprefix("predict_")
        a = per[head]
        a["n_stages"] += 1
        a["wall_s"] += s["wall_s"]
        a["cpu_s"] += s["cpu_s"]
        a["n_pixels"] += s.get("n_pixels") or 0
        a["peak_rss_mib"] = max(a["peak_rss_mib"], s.get("peak_rss_mib") or 0)
    return {
        "log": rel(path),
        "host": d.get("host"),
        "cpu_count": d.get("cpu_count"),
        "gpu": d.get("gpu"),
        "totals": d["totals"],
        "per_head": dict(per),
    }


def map_costs(maps: Path, jobs: tuple[str, ...], require_all: bool = True) -> dict:
    """Cost of the map jobs under `maps`; require_all=False skips the jobs without a
    cost_log.json (at least one must be there)."""
    out = {}
    for job in jobs:
        if not require_all and not (maps / job / "cost_log.json").is_file():
            continue
        d = json.loads((maps / job / "cost_log.json").read_text())
        man = json.loads((maps / job / "manifest.json").read_text())
        st = defaultdict(lambda: {"n": 0, "wall_s": 0.0, "cpu_s": 0.0})
        n_pix = 0
        for s in d["stages"]:
            kind = s["name"].split(":")[0]
            st[kind]["n"] += 1
            st[kind]["wall_s"] += s["wall_s"]
            st[kind]["cpu_s"] += s["cpu_s"]
            if kind == "predict":
                n_pix += s.get("n_pixels") or 0
        tiles = man["tiles"]
        read_s = sum(t["read_s"] for t in tiles.values())
        predict_s = sum(t["predict_s"] for t in tiles.values())
        tile_wall_s = sum(t["wall_s"] for t in tiles.values())
        out[job] = {
            "read_s": read_s,
            "predict_s": predict_s,
            "tile_wall_s": tile_wall_s,
            "read_frac": read_s / tile_wall_s,
            "predict_frac": predict_s / tile_wall_s,
            "log": rel(maps / job / "cost_log.json"),
            "host": d.get("host"),
            "cpu_count": d.get("cpu_count"),
            "head": man["head"],
            "input": man["input"],
            "n_tiles": len(tiles),
            "n_pixels_predicted": n_pix,
            "n_pixels_valid": sum(t["n_valid"] for t in tiles.values()),
            "wall_s": d["totals"]["wall_s"],
            "cpu_s": d["totals"]["cpu_s"],
            "peak_rss_mib": d["totals"]["peak_rss_mib"],
            "stages": dict(st),
        }
    if not out:
        raise SystemExit(f"{maps}: none of the map jobs {list(jobs)} has a cost_log.json")
    return out


def stage_cost(path: Path) -> dict:
    """A compass_cost cost_log.json of any job: host, totals and the stages summed per kind
    (the stage name up to its first ':', e.g. 'cv:update_1_s0:xgb' -> 'cv')."""
    d = json.loads(path.read_text())
    kinds: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "wall_s": 0.0, "cpu_s": 0.0, "peak_rss_mib": 0.0}
    )
    for s in d["stages"]:
        k = kinds[s["name"].split(":")[0]]
        k["n"] += 1
        k["wall_s"] += s["wall_s"]
        k["cpu_s"] += s["cpu_s"]
        k["peak_rss_mib"] = max(k["peak_rss_mib"], s.get("peak_rss_mib") or 0)
    return {
        "log": rel(path),
        "host": d.get("host"),
        "cpu_count": d.get("cpu_count"),
        "gpu": d.get("gpu"),
        "totals": d["totals"],
        "per_kind": dict(kinds),
    }


REPORTED_KEYS = ("product", "host", "what", "wall_s", "source")


def load_reported(path: Path) -> list[dict]:
    """Costs copied by hand from a status log (the log itself not on this host); every
    entry needs REPORTED_KEYS and a positive wall_s."""
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise SystemExit(f"{path}: want a JSON list of objects")
    for i, r in enumerate(rows):
        miss = [k for k in REPORTED_KEYS if k not in r]
        if miss:
            raise SystemExit(f"{path}: entry {i} lacks {miss}")
        if not float(r["wall_s"]) > 0:
            raise SystemExit(f"{path}: entry {i} has wall_s {r['wall_s']}")
    return rows


PRODUCT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def split_spec(text: str, n_fields: int) -> list[str] | None:
    """'aef:workstation:path' -> ['aef', 'workstation', 'path'] (n_fields 3) or 'aef:path' ->
    ['aef', 'path'] (n_fields 2); None for the old bare path form (no product prefix)."""
    parts = text.split(":", n_fields - 1)
    if len(parts) < n_fields or not PRODUCT_RE.match(parts[0]):
        if ":" in text and n_fields == 3 and PRODUCT_RE.match(parts[0]):
            raise SystemExit(f"{text!r}: want PRODUCT:HOST:PATH")
        return None
    if any(not x for x in parts):
        raise SystemExit(f"{text!r}: empty field")
    return parts


def merge_sweeps(parsed: list[tuple[str, dict]]) -> dict:
    """One product's sweep block from several (host, parse_sweep) logs: the build from the
    one log that has it, every fit with its host; a config key fitted in two logs, or a
    build in two logs, is refused."""
    builds = [(h, d) for h, d in parsed if d["build_wall_s"] is not None]
    if len(builds) != 1:
        raise SystemExit(
            f"want the dataset build in exactly one log, found {len(builds)}: "
            + ", ".join(d["log"] for _, d in builds)
        )
    fits: dict[str, Any] = {}
    for host, d in parsed:
        for cfg, f in d["fits"].items():
            if cfg in fits:
                raise SystemExit(f"{cfg} fitted in {fits[cfg]['log']} and {d['log']}")
            fits[cfg] = {**f, "host": host, "log": d["log"]}
    host, b = builds[0]
    return {
        "log": b["log"],
        "logs": [
            {
                "log": d["log"],
                "host": h,
                "sweep_wall_s": d["sweep_wall_s"],
                "process": d.get("process"),
            }
            for h, d in parsed
        ],
        "build_wall_s": b["build_wall_s"],
        "build_host": host,
        "sweep_wall_s": sum(d["sweep_wall_s"] for _, d in parsed),
        "fits": fits,
    }


def apply_old_defaults(args: argparse.Namespace) -> None:
    """The old one-product form: no --sweep-log, or only bare paths (no PRODUCT: prefix),
    fills --eval-cost and --maps with the B1 defaults when they are not given."""
    if args.sweep_log is None:
        args.sweep_log = [str(SWEEP_LOG)]
    if all(split_spec(t, 3) is None for t in args.sweep_log):
        args.eval_cost = args.eval_cost or [str(EVAL_COST)]
        args.maps = args.maps or [str(MAPS)]
    args.eval_cost = args.eval_cost or []
    args.maps = args.maps or []


def collect(args: argparse.Namespace) -> dict[str, dict]:
    """Per product: sweep (merged logs), eval and maps blocks from the CLI specs."""
    products: dict[str, dict] = defaultdict(dict)
    evals: dict[str, Path] = {}
    for t in args.eval_cost:
        sp = split_spec(t, 2)
        name, path = sp or ("aef", t)
        if name in evals:
            raise SystemExit(f"--eval-cost: two cost logs for {name}")
        evals[name] = Path(path)
    for name, path in evals.items():
        products[name]["eval"] = eval_cost(path)
    logs: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for t in args.sweep_log:
        sp = split_spec(t, 3)
        if sp:
            name, host, path = sp
        else:  # old form: one AEF log on the eval host
            name, path = "aef", t
            host = products.get("aef", {}).get("eval", {}).get("host")
        logs[name].append((host, parse_sweep(Path(path), require_build=False)))
    for name, parsed in logs.items():
        products[name]["sweep"] = merge_sweeps(parsed)
    seen_maps: set[str] = set()
    for t in args.maps:
        sp = split_spec(t, 2)
        name, path = sp or ("aef", t)
        if name in seen_maps:
            raise SystemExit(f"--maps: two map roots for {name}")
        seen_maps.add(name)
        products[name]["maps"] = map_costs(Path(path), MAP_JOBS, require_all=sp is None)
    for t in getattr(args, "stage_cost", None) or []:
        sp = split_spec(t, 3)
        if sp is None:
            raise SystemExit(f"--stage-cost {t!r}: want PRODUCT:LABEL:PATH")
        name, label, path = sp
        stages = products[name].setdefault("stages", {})
        if label in stages:
            raise SystemExit(f"--stage-cost: two cost logs for {name} {label}")
        stages[label] = stage_cost(Path(path))
    if getattr(args, "reported", None) is not None:
        for r in load_reported(args.reported):
            products[r["product"]].setdefault("reported", []).append(r)
    for name, blk in products.items():
        if "sweep" not in blk:
            raise SystemExit(f"product {name}: no --sweep-log")
    return dict(products)


def acquisition(manifest: Path, download_log: Path) -> dict:
    m = json.loads(manifest.read_text())
    files = m["files"]
    volume = sum(f["size"] for f in files)
    years = sorted({f["year"] for f in files})
    tiles = sorted({f["tile"] for f in files})
    ok = re.findall(r"^\[ok\] (\S+) (\d+)s", download_log.read_text(), re.MULTILINE)
    saved = re.findall(r"Saved \(([\d.]+) MB\)", download_log.read_text())
    if not ok:
        raise SystemExit(f"{download_log}: no [ok] lines")
    dl_s = sum(int(s) for _, s in ok)
    dl_bytes = sum(float(mb) for mb in saved) * 1e6
    rate = dl_bytes / dl_s
    return {
        "manifest": rel(manifest),
        "n_files": len(files),
        "n_tiles": len(tiles),
        "years": years,
        "volume_bytes": volume,
        "source": sorted({f["source"] for f in files}),
        "download": {
            "log": rel(download_log),
            "n_files": len(ok),
            "bytes": dl_bytes,
            "wall_s": dl_s,
            "bytes_per_s": rate,
            "note": "the 2019 tiles, fetched one after another on this machine with "
            "deltabit download_aef_geotiff.py from the tge-labs/aef-mosaic Zarr on Source "
            "Coop; 2020-2025 were copied from a colleague's download of the same files",
        },
        "download_full_set_extrapolated_s": volume / rate,
    }


def product_rows(products: dict[str, dict]) -> list[str]:
    """One Markdown row per product: build, fits, held-out prediction and maps, each
    with its host(s)."""
    h = lambda s: f"{s / 3600:.2f} h"  # noqa: E731
    rows = [
        "| product | build (host) | fits, sum (hosts) | held-out prediction (host) | maps (host) |",
        "|---|---|---|---|---|",
    ]
    for name, blk in products.items():
        sw = blk["sweep"]
        fits = sw["fits"]
        fit_hosts = sorted({str(f["host"]) for f in fits.values()})
        ev = blk.get("eval")
        ev_txt = (
            f"{ev['totals']['wall_s'] / 60:.1f} min ({ev['host']})" if ev is not None else "n/a"
        )
        mp = blk.get("maps") or {}
        mp_hosts = sorted({str(j["host"]) for j in mp.values()})
        mp_txt = (
            f"{h(sum(j['wall_s'] for j in mp.values()))}, {len(mp)} jobs ({', '.join(mp_hosts)})"
            if mp
            else "n/a"
        )
        if fits:
            fit_txt = (
                f"{h(sum(f['wall_s'] for f in fits.values()))}, {len(fits)} fits "
                f"({', '.join(fit_hosts)})"
            )
            if blk.get("reported"):
                fit_txt += "; more in the Reported table"
        elif blk.get("reported"):
            fit_txt = "n/a (no log here; see the Reported table)"
        else:
            fit_txt = "n/a (no fit log)"
        rows.append(
            f"| {name} | {h(sw['build_wall_s'])} ({sw['build_host']}) | "
            f"{fit_txt} | {ev_txt} | {mp_txt} |"
        )
    rows += ["", "| product | fit | wall-clock | host | log |", "|---|---|---:|---|---|"]
    for name, blk in products.items():
        for cfg, f in blk["sweep"]["fits"].items():
            rows.append(
                f"| {name} | {cfg} ({f['mode']}, {f['head']}) | {h(f['wall_s'])} | {f['host']} | {f['log']} |"
            )
    timed = [
        (name, lg)
        for name, blk in products.items()
        for lg in blk["sweep"].get("logs", [])
        if lg.get("process")
    ]
    if timed:
        rows += [
            "",
            "Whole processes of the logs with a /usr/bin/time block (builds and fits; a fit "
            "includes loading the cache):",
            "",
            "| product | log | wall-clock | CPU-h | max RSS | host |",
            "|---|---|---:|---:|---:|---|",
        ]
        for name, lg in timed:
            p = lg["process"]
            rss = "" if p["max_rss_gib"] is None else f"{p['max_rss_gib']:.1f} GiB"
            rows.append(
                f"| {name} | {Path(lg['log']).name} | {h(p['wall_s'])} | "
                f"{p['cpu_s'] / 3600:.1f} | {rss} | {lg['host']} |"
            )
    if any(blk.get("stages") for blk in products.values()):
        rows += [
            "",
            "| product | job | wall-clock | CPU-h | peak RSS | host | stages |",
            "|---|---|---:|---:|---:|---|---|",
        ]
        for name, blk in products.items():
            for label, s in (blk.get("stages") or {}).items():
                kinds = ", ".join(
                    f"{k} {v['n']}x {h(v['wall_s'])}" for k, v in s["per_kind"].items()
                )
                rows.append(
                    f"| {name} | {label} | {h(s['totals']['wall_s'])} | "
                    f"{s['totals']['cpu_s'] / 3600:.1f} | "
                    f"{s['totals']['peak_rss_mib'] / 1024:.0f} GiB | {s['host']} | {kinds} |"
                )
    if any(blk.get("reported") for blk in products.values()):
        rows += [
            "",
            "Reported (copied from the status log; the logs are not on this host):",
            "",
            "| product | what | wall-clock | peak RSS | host | source |",
            "|---|---|---:|---:|---|---|",
        ]
        for name, blk in products.items():
            for r in blk.get("reported") or []:
                rss = r.get("peak_rss")
                unit = r.get("peak_rss_unit", "GiB")
                rows.append(
                    f"| {name} | {r['what']} | {h(float(r['wall_s']))} | "
                    f"{'' if rss is None else f'{rss:.0f} {unit}'} | {r['host']} | {r['source']} |"
                )
    return rows


def md(res: dict) -> str:
    h = lambda s: f"{s / 3600:.2f} h"  # noqa: E731
    sw, ev, mp, ac = res["sweep"], res["eval"], res["maps"], res["acquisition"]
    L = [
        f"C1 cost table inputs ({res['generated']}, git {res['git_hash']}); main product "
        f"{res.get('main_product', 'aef')}; eval host "
        f"{ev['host']}, {ev['cpu_count']} cores, GPU {ev['gpu']} (used by the MLP only).",
        "",
        "| line | wall-clock | CPU-h | note |",
        "|---|---:|---:|---|",
        f"| AEF acquisition, {ac['n_files']} files, {ac['volume_bytes'] / 1e12:.2f} TB | "
        f"{h(ac['download_full_set_extrapolated_s'])} (extrapolated) | | measured "
        f"{ac['download']['n_files']} files, {ac['download']['bytes'] / 1e9:.0f} GB in "
        f"{h(ac['download']['wall_s'])}, {ac['download']['bytes_per_s'] / 1e6:.0f} MB/s |",
        f"| training-set build | {h(sw['build_wall_s'])} | | {sw['log']} |",
    ]
    for cfg, f in sw["fits"].items():
        L.append(
            f"| fit {cfg} ({f['mode']}, {f['head']}) | {h(f['wall_s'])} | | "
            f"{f['n_train_rows']:,} training rows (sum of the five folds) |"
        )
    for head, a in ev["per_head"].items():
        L.append(
            f"| held-out prediction {head} | {a['wall_s'] / 60:.1f} min | "
            f"{a['cpu_s'] / 3600:.2f} | {a['n_pixels']:,} pixel-inputs over {a['n_stages']} stages |"
        )
    if not mp:
        L.append("| maps | n/a | | no maps of the main product on this set-up |")
    for job, j in mp.items():
        L.append(
            f"| map {job} ({j['head']}) | {h(j['wall_s'])} | {j['cpu_s'] / 3600:.2f} | "
            f"{j['n_tiles']} tiles, {j['n_pixels_valid'] / 1e9:.2f} G valid pixels, read "
            f"{100 * j['read_frac']:.0f} % / model {100 * j['predict_frac']:.0f} % of the tile "
            f"wall-clock, peak {j['peak_rss_mib'] / 1024:.1f} GiB |"
        )
    if res.get("products"):
        L += [
            "",
            "Per product (build and fit hosts as given with --sweep-log; eval and map hosts "
            "from their cost logs):",
            "",
            *product_rows(res["products"]),
        ]
    L += ["", "Comparators (as the papers state them):"]
    for k, c in res["comparators"].items():
        L.append(f"- {k}: {c['what']}; GPU {c['gpu']}; {c['source']}")
    return "\n".join(L) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sweep-log",
        action="append",
        default=None,
        help="PRODUCT:HOST:PATH, repeatable (old form: PATH, the AEF log; default the B1 log)",
    )
    ap.add_argument(
        "--eval-cost",
        action="append",
        default=None,
        help="PRODUCT:PATH of rq1_eval's cost_log.json, repeatable (old form: PATH)",
    )
    ap.add_argument(
        "--maps",
        action="append",
        default=None,
        help="PRODUCT:DIR of the c2_maps.py jobs, repeatable (old form: DIR, all four jobs)",
    )
    ap.add_argument(
        "--no-main-maps",
        action="store_true",
        help="the main product has no maps on this set-up (n/a in the tables)",
    )
    ap.add_argument(
        "--main-maps-windows-only",
        action="store_true",
        help="the main product has the two window map jobs only (paper_tables_v2)",
    )
    ap.add_argument(
        "--stage-cost",
        action="append",
        default=None,
        help="PRODUCT:LABEL:PATH of any other cost_log.json (e.g. U1), repeatable",
    )
    ap.add_argument(
        "--reported",
        type=Path,
        default=None,
        help="JSON list of costs copied from a status log (product, host, what, wall_s, source)",
    )
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--download-log", type=Path, default=DOWNLOAD_LOG)
    ap.add_argument("--out", type=Path, default=OUT)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    apply_old_defaults(args)
    products = collect(args)
    main_product = "aef" if "aef" in products else next(iter(products))
    blk = products[main_product]
    if args.no_main_maps:
        if "maps" in blk:
            raise SystemExit(f"--no-main-maps with --maps for {main_product}")
        blk["maps"] = {}
    if "eval" not in blk or "maps" not in blk:
        raise SystemExit(f"main product {main_product}: give its --eval-cost and --maps")
    need = MAP_JOBS[:2] if args.main_maps_windows_only else MAP_JOBS
    missing = [j for j in need if j not in blk["maps"]]
    if missing and not args.no_main_maps:
        raise SystemExit(
            f"main product {main_product}: the map jobs {missing} have no cost_log.json under "
            "its --maps; the cost table needs every job of "
            f"{list(need)}"
        )
    res = {
        "generated": dt.date.today().isoformat(),
        "git_hash": _git_hash(),
        "main_product": main_product,
        "sweep": blk["sweep"],
        "eval": blk["eval"],
        "maps": blk["maps"],
        "main_maps_na": bool(args.no_main_maps),
        "products": products,
        "acquisition": acquisition(args.manifest, args.download_log),
        "comparators": COMPARATORS,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cost.json").write_text(json.dumps(res, indent=1))
    text = md(res)
    (args.out / "cost.md").write_text(text)
    print(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
