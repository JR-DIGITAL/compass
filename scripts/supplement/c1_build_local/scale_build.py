"""Scale the local sample builds (run_build.sh, --build-tiles) to a full-build wall time.

Why not scale the whole sample wall time by labelled pixels: the sample build runs every
label-side step in full (1 km exclusion mask, held-out cells, the ForTy2020 and WorldCover
sampler scans over the whole AOI, twice for AEF: record pass and replay), and those take the
same time whatever the tile set. Only the embedding reads and the cache write shrink with the
sample. So each build log is cut into stages at its timestamped header lines, and

  full local estimate = sum of the fixed stages (as measured in the local sample build)
                      + sum over read stages of  sample stage time x (full count / sample count)
                      + post stage (buffer, CV groups, cache write) x (full rows / sample rows)

The count of a read stage is the unit its cost follows in the code:
  - AEF point reads (one batch for all map-derived draws, aef_classifier.lookup_all_years):
    each tile-year file is read block by block, every 256 x 256 block holding a point once,
    so the cost follows the blocks read: the sum of N over the 'Reading N AEF blocks' lines.
  - TESSERA / OlmoEarth point reads (forest and WorldCover draws, sample_points by chunk):
    the points read, i.e. the 'px full coverage' of the stage.
  - polygon reads (CSSVD, Ghana farms and points, COLD-CI; AEF rio_mask per polygon and year,
    TESSERA/OlmoEarth batches of 200k px): the pixels kept ('N px' of the stage's summary
    line). As a check the same is done with the units ('from a/b farms|points|polygons'),
    which covers a per-polygon overhead; both are reported.
The full counts come from the share build's log (the same lines), the sample counts from the
sample log. Also reported: the share build's own split (fixed / read / post), and a second
estimate that keeps the share build's fixed and post stages and replaces only its reads.

Usage: python3 scale_build.py --pair aef:<sample log>:<share log> [...] --out build_local_scaled.json
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

TS = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\]\s*(.*)$")

# (substring, stage name, kind); kind: fixed | read | post | end
MARKERS = [
    ("Building wide dataset", "setup", "fixed"),
    ("Extracting CSSVD cocoa positive", "cssvd", "read"),
    ("Point batch: recording", "aef_record_pass", "fixed"),
    ("Point batch: the draws again", "aef_replay", "fixed"),
    ("Sampling held-out map-derived", "map_holdout_scan", "fixed"),
    ("Sampling forest negatives", "forest_scan", "fixed"),
    ("ForTy2020: drew", "forest_points", "read"),
    ("Forest background:", "after_forest", "fixed"),
    ("Sampling WorldCover negatives", "worldcover_scan", "fixed"),
    ("Total WorldCover background candidates", "worldcover_points", "read"),
    ("WorldCover background:", "after_worldcover", "fixed"),
    ("Extracting Ghana reference-dataset cocoa positives", "ghana_cocoa_train", "read"),
    ("Extracting COLD-CI cocoa positives", "coldci_cocoa_train", "read"),
    ("Extracting Ghana reference-dataset land-use negatives", "ghana_point_train", "read"),
    ("Extracting COLD-CI background negatives", "coldci_bg_train", "read"),
    ("Extracting Ghana/COLD-CI held-out sets", "holdout_header", "fixed"),
    ("Extracting Ghana reference-dataset cocoa held-out", "ghana_cocoa_holdout", "read"),
    ("Extracting Ghana reference-dataset land-use held-out", "ghana_point_holdout", "read"),
    ("Extracting COLD-CI cocoa held-out", "coldci_cocoa_holdout", "read"),
    ("Extracting COLD-CI background held-out", "coldci_bg_holdout", "read"),
    ("Extraction (", "post_buffer_groups", "post"),
    ("Unit ids:", "post_cache_write", "post"),
    ("Cached wide dataset", "end", "end"),
]
PX = re.compile(r"([\d,]+) px")
UNITS = re.compile(r"from (\d+)/\d+ (?:farms|points|polygons)")
BLOCKS = re.compile(r"Reading ([\d,]+) AEF blocks")
TIME_V = {
    "wall": re.compile(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)"),
    "user": re.compile(r"User time \(seconds\): ([\d.]+)"),
    "sys": re.compile(r"System time \(seconds\): ([\d.]+)"),
    "rss_kb": re.compile(r"Maximum resident set size \(kbytes\): (\d+)"),
    "exit": re.compile(r"Exit status: (\d+)"),
}


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def _hms(s: str) -> float:
    parts = [float(p) for p in s.split(":")]
    return sum(p * 60**i for i, p in enumerate(reversed(parts)))


def parse(log: Path) -> dict:
    """Stages (name, kind, seconds, px, units) in log order, the AEF block count of the batch
    read, and the /usr/bin/time block. AEF logs: everything from the record pass to the
    replay that is not the block read counts as fixed (the sampler scans), the block read
    as one read stage; the replayed held-out draws are fixed too (values from the batch)."""
    lines = log.read_text(errors="replace").splitlines()
    is_aef_batch = any("Point batch: recording" in ln for ln in lines)
    stages: list[dict] = []
    day = 0
    prev_t = None
    cur = None
    # AEF batch logs: 'record' (sampler scans, nothing read) until the first block read,
    # 'blocks' (the batch read) until the replay, 'replay' (scans again, values from the
    # batch) until the Ghana extraction; the held-out map-derived replay likewise until
    # 'Extraction ('. Inside these modes the generic markers are ignored.
    mode = None
    for ln in lines:
        m = TS.match(ln)
        if not m:
            continue
        h, mi, s, msg = int(m[1]), int(m[2]), int(m[3]), m[4]
        t = datetime(2000, 1, 1, h, mi, s) + timedelta(days=day)
        if prev_t is not None and t < prev_t - timedelta(hours=1):
            day += 1
            t += timedelta(days=1)
        prev_t = t
        new = None
        if mode == "record" and BLOCKS.search(msg):
            new, mode = ("aef_point_batch_read", "read"), "blocks"
        elif mode in ("record", "blocks") and "Point batch: the draws again" in msg:
            new, mode = ("aef_replay", "fixed"), "replay"
        elif mode == "replay" and "Extracting Ghana reference-dataset cocoa positives" in msg:
            new, mode = ("ghana_cocoa_train", "read"), None
        elif mode == "holdout_replay" and "Extraction (" in msg:
            new, mode = ("post_buffer_groups", "post"), None
        elif mode is None:
            for sub, name, kind in MARKERS:
                if sub in msg:
                    new = (name, kind)
                    break
            if new and new[0] == "aef_record_pass":
                mode = "record"
            elif new and new[0] == "map_holdout_scan" and is_aef_batch:
                new, mode = ("map_holdout_replay", "fixed"), "holdout_replay"
        if new is not None:
            if cur is not None:
                # 'Forest background: N px' / 'WorldCover background: N px' close the point
                # read they report: their count belongs to the stage that ends here.
                if cur["kind"] == "read" and "background:" in msg and PX.search(msg):
                    cur["px"] = (cur["px"] or 0) + _num(PX.search(msg)[1])
                cur["seconds"] = (t - cur["_t0"]).total_seconds()
                stages.append(cur)
            cur = None if new[1] == "end" else {"name": new[0], "kind": new[1], "_t0": t,
                                               "px": None, "units": None, "blocks": 0}  # fmt: skip
            if new[1] == "end":
                break
        if cur is not None:
            b = BLOCKS.search(msg)
            if b:
                cur["blocks"] += _num(b[1])
            if cur["kind"] == "read":
                p = PX.search(msg)
                summary = any(
                    k in msg
                    for k in ("Positives:", "positives:", "negatives:", "held-out:",
                              "background:", "Ghana positives", "Ghana negatives")
                )  # fmt: skip
                if p and summary:
                    cur["px"] = (cur["px"] or 0) + _num(p[1])
                    u = UNITS.search(msg)
                    if u:
                        cur["units"] = (cur["units"] or 0) + int(u[1])
    for st in stages:
        st.pop("_t0", None)
    tv = {}
    text = "\n".join(lines)
    for k, rx in TIME_V.items():
        m = rx.search(text)
        if m:
            tv[k] = _hms(m[1]) if k == "wall" else float(m[1])
    rows = None
    m = re.search(r"--build-only: dataset cache \S+ \(([\d.]+) GiB\)", text)
    cache_gib = float(m[1]) if m else None
    return {"log": str(log), "stages": stages, "time_v": tv, "cache_gib": cache_gib,
            "rows": rows, "aef_batch": is_aef_batch}  # fmt: skip


def _merge(stages: list[dict]) -> dict:
    """name -> summed seconds/px/units/blocks (a name can occur twice, e.g. forest_scan)."""
    out: dict = {}
    for s in stages:
        o = out.setdefault(s["name"], {"kind": s["kind"], "seconds": 0.0, "px": 0, "units": 0,
                                       "blocks": 0, "n": 0})  # fmt: skip
        o["seconds"] += s["seconds"]
        o["px"] += s["px"] or 0
        o["units"] += s["units"] or 0
        o["blocks"] += s["blocks"]
        o["n"] += 1
    return out


def scale(sample: dict, full: dict) -> dict:
    S, F = _merge(sample["stages"]), _merge(full["stages"])
    rows_ratio = (
        full["cache_gib"] / sample["cache_gib"] if full["cache_gib"] and sample["cache_gib"] else None
    )
    per_stage, tot = [], {"fixed": 0.0, "read_px": 0.0, "read_units": 0.0, "post": 0.0}
    share = {"fixed": 0.0, "read": 0.0, "post": 0.0}
    for name in dict.fromkeys(list(F) + list(S)):
        s, f = S.get(name), F.get(name)
        kind = (f or s)["kind"]
        if f is not None:
            share[kind] += f["seconds"]
        row = {"stage": name, "kind": kind, "sample_s": s and s["seconds"], "share_full_s": f and f["seconds"]}
        if s is None:
            row["note"] = "not in the sample log"
            per_stage.append(row)
            continue
        if kind == "fixed":
            row["est_full_local_s"] = s["seconds"]
            tot["fixed"] += s["seconds"]
        elif kind == "post":
            r = rows_ratio or 1.0
            row.update(factor=r, est_full_local_s=s["seconds"] * r)
            tot["post"] += s["seconds"] * r
        else:
            unit = "blocks" if name == "aef_point_batch_read" else "px"
            fs, ss = (f or {}).get(unit, 0), s[unit]
            fac = fs / ss if ss else None
            fu = (f or {}).get("units", 0) / s["units"] if s["units"] else fac
            row.update(unit=unit, full_count=fs, sample_count=ss, factor=fac, factor_units=fu,
                       est_full_local_s=(s["seconds"] * fac) if fac else None,
                       est_full_local_s_units=(s["seconds"] * fu) if fu else None)  # fmt: skip
            if fac is None:
                row["note"] = "no count in the sample (nothing read): share time kept"
                row["est_full_local_s"] = (f or {}).get("seconds", 0.0)
            tot["read_px"] += row["est_full_local_s"] or 0.0
            tot["read_units"] += row.get("est_full_local_s_units") or row["est_full_local_s"] or 0.0
        per_stage.append(row)
    est = tot["fixed"] + tot["read_px"] + tot["post"]
    est_u = tot["fixed"] + tot["read_units"] + tot["post"]
    est_b = share["fixed"] + tot["read_px"] + share["post"]
    return {
        "per_stage": per_stage,
        "rows_ratio_by_cache_size": rows_ratio,
        "share_full_split_s": share,
        "share_full_wall_s": full["time_v"].get("wall"),
        "share_full_cpu_s": (full["time_v"].get("user", 0) + full["time_v"].get("sys", 0)) or None,
        "share_full_max_rss_gib": full["time_v"].get("rss_kb", 0) / 2**20 or None,
        "sample_wall_s": sample["time_v"].get("wall"),
        "sample_cpu_s": (sample["time_v"].get("user", 0) + sample["time_v"].get("sys", 0)) or None,
        "sample_max_rss_gib": sample["time_v"].get("rss_kb", 0) / 2**20 or None,
        "sample_exit": sample["time_v"].get("exit"),
        "est_full_local_s": est,
        "est_full_local_h": est / 3600,
        "est_full_local_h_units": est_u / 3600,
        "est_full_local_h_share_fixed": est_b / 3600,
        "est_parts_s": tot,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pair", action="append", required=True, help="product:sample_log:share_log")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for p in a.pair:
        prod, sl, fl = p.split(":")
        sample, full = parse(Path(sl)), parse(Path(fl))
        res[prod] = {"sample_log": sl, "share_log": fl, **scale(sample, full)}
        r = res[prod]
        print(
            f"{prod}: share build {r['share_full_wall_s'] / 3600:.2f} h wall, "
            f"{(r['share_full_cpu_s'] or 0) / 3600:.2f} CPU-h; sample {r['sample_wall_s'] or 0:.0f} s, "
            f"peak RSS {r['sample_max_rss_gib'] or 0:.1f} GiB; full local estimate "
            f"{r['est_full_local_h']:.2f} h (units: {r['est_full_local_h_units']:.2f} h; with the "
            f"share's fixed+post: {r['est_full_local_h_share_fixed']:.2f} h)"
        )
        for row in r["per_stage"]:
            print(
                f"   {row['stage']:<24} {row['kind']:<5} sample {row['sample_s'] or 0:8.0f} s  "
                f"share {row['share_full_s'] or 0:8.0f} s  x{row.get('factor') or 1:8.2f}  "
                f"-> {row.get('est_full_local_s') or 0:8.0f} s  {row.get('note', '')}"
            )
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
