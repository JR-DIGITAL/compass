"""Per-stage cost log (experiments.yaml I8) behind the RQ4 cost table (C1).

Usage:

    cost = CostLog(run="B1_aef", embedding="aef")
    with cost.stage("extract", n_pixels=n, n_dims=192) as st:
        ...
        st.count("polygons", 1234)
    with cost.stage("fit", n_pixels=n, n_dims=192, head="lr"):
        ...
    cost.write("data/results/B1_aef/cost_log.json")
    print(cost.summary())

Each stage records wall-clock seconds, process CPU seconds (user + system, all threads),
the peak resident set size of the process in MiB (resource.getrusage, high-water mark
since process start, so it is monotone over a run; psutil's current RSS at stage end is
added when psutil is installed), host name, CPU count, the GPU name when torch sees one,
and free-form counters. Extra keyword arguments to `stage` are stored as counters.

How the RQ4 cost table (experiments.yaml C1, tab:rq4-cost) is produced:

1. B1 writes data/results/B1_<embedding>/cost_log.json for each embedding (extract, fit
   per head, predict on the held-out set). C2 writes the same file for the full-AOI map
   run (44 tiles; one stage per tile or one stage per year or window, wall-clock end to
   end).
2. The table rows are the stage names; the columns are wall_s, cpu_s, peak_rss_mib,
   n_pixels, n_dims, host, and gpu. Our totals are the sums of wall_s per stage over the
   log; "CPU-hours" is cpu_s / 3600 summed over stages, and GPU-hours is 0 for
   scikit-learn heads (gpu is null) or wall_s / 3600 of the stages that report a GPU.
3. Comparator rows (Orlowski: 5 U-Nets x 4 inputs x 80 epochs; Kalischek: 10 runs x
   about 5 days) are converted to GPU-hours from the published numbers, not measured
   here. Money appears only in the discussion.
4. Because peak RSS is a process-wide high-water mark, run extraction, fit and predict in
   one process in that order, or compare stages only through the per-stage wall and CPU
   times; the table reports the maximum over stages as the run's memory need.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def _peak_rss_mib() -> float:
    """High-water RSS of this process in MiB (ru_maxrss is KiB on Linux, bytes on macOS)."""
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / (1024 * 1024) if sys.platform == "darwin" else v / 1024


def _current_rss_mib() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _gpu_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return None


def _cpu_seconds() -> float:
    t = os.times()
    return t.user + t.system


class Stage:
    """Handle yielded by `CostLog.stage`; `count` adds free-form counters."""

    def __init__(self, record: dict) -> None:
        self.record = record

    def count(self, name: str, value: float) -> None:
        self.record["counters"][name] = value


class CostLog:
    """Collects one record per stage; serialises to JSON and a text summary."""

    def __init__(self, **meta: object) -> None:
        self.meta = dict(meta)
        self.host = platform.node()
        self.cpu_count = os.cpu_count()
        self.gpu = _gpu_name()
        self.stages: list[dict] = []

    @contextmanager
    def stage(
        self, name: str, n_pixels: int | None = None, n_dims: int | None = None, **counters: object
    ):
        rec: dict = {
            "name": name,
            "n_pixels": n_pixels,
            "n_dims": n_dims,
            "host": self.host,
            "cpu_count": self.cpu_count,
            "gpu": self.gpu,
            "counters": dict(counters),
        }
        wall0, cpu0 = time.perf_counter(), _cpu_seconds()
        try:
            yield Stage(rec)
        finally:
            rec["wall_s"] = time.perf_counter() - wall0
            rec["cpu_s"] = _cpu_seconds() - cpu0
            rec["peak_rss_mib"] = _peak_rss_mib()
            rss = _current_rss_mib()
            if rss is not None:
                rec["rss_end_mib"] = rss
            self.stages.append(rec)

    def totals(self) -> dict:
        return {
            "wall_s": sum(s["wall_s"] for s in self.stages),
            "cpu_s": sum(s["cpu_s"] for s in self.stages),
            "peak_rss_mib": max((s["peak_rss_mib"] for s in self.stages), default=0.0),
        }

    def to_json(self) -> str:
        doc = {
            "meta": self.meta,
            "host": self.host,
            "cpu_count": self.cpu_count,
            "gpu": self.gpu,
            "stages": self.stages,
            "totals": self.totals(),
        }
        return json.dumps(doc, indent=2, sort_keys=True) + "\n"

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json())
        return p

    def summary(self) -> str:
        head = (
            f"{'stage':<16}{'wall_s':>10}{'cpu_s':>10}{'peak_MiB':>10}{'n_pixels':>12}{'n_dims':>8}"
        )
        rows = [head, "-" * len(head)]
        for s in self.stages:
            npx = "" if s["n_pixels"] is None else f"{s['n_pixels']:,}"
            nd = "" if s["n_dims"] is None else str(s["n_dims"])
            rows.append(
                f"{s['name']:<16}{s['wall_s']:>10.2f}{s['cpu_s']:>10.2f}"
                f"{s['peak_rss_mib']:>10.0f}{npx:>12}{nd:>8}"
            )
        t = self.totals()
        rows.append(
            f"{'total':<16}{t['wall_s']:>10.2f}{t['cpu_s']:>10.2f}{t['peak_rss_mib']:>10.0f}"
        )
        rows.append(f"host={self.host} cpus={self.cpu_count} gpu={self.gpu or 'none'}")
        return "\n".join(rows)
