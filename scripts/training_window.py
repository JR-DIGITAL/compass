"""Training-window rows of a dataset cache with the main runs' training set-up, shared by
x2_transfer.py, l_ablation.py and e0_multiclass.py (RQ3, RQ4 and E0 on the no-mining set-up).

The main fits (`aef_yearwindow_sweep.py --spec-b1 --fit-only --weighting b1-shares
--weighting-reference <json> --drop-train-classes galamsey`) drop the training rows of the
named background classes (sweep.train_class_drop), scale the reference source shares by the
kept fraction of each source (sweep.adjust_reference_shares) and weight every row with
cc.b1_share_weights. load_training_rows does exactly that on the cache rows, with the same
StackedRows reader (memory-mapped stacks, only the training-window years of the kept rows
come into RAM) and returns the rows plus the weights. TrainingRows.weights(mask) gives the
weights of any row subset (CIV-only, Ghana-only, a share of the units, ...): the same
adjusted reference shares, renormalised over the sources present in the subset
(cc.b1_share_weights). On the full set they equal the sweep's weights.

The set-up (weighting, reference shares, dropped training classes) is read from the
run_config.json of the run whose models are the reference ("all", the B1 binary model),
so a downstream fit can not silently differ from it; --drop-train-classes on the command
line must name the run's classes. The held-out drop (--drop-classes, rq1_eval's) defaults
to the training drop.

Memory: X is (n_kept, len(train) * D) float32, plus units/sources/groups (object arrays,
~70 B per row each). OlmoEarth 128-d, 2019-2021, ~21 M rows: X ~32 GB, metadata ~5 GB.
X is filled chunk by chunk (fill_window), and the mapped pages of each chunk are released
after it is copied (release_rows), so the resident set does not also hold the stacks.
"""

from __future__ import annotations

import mmap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aef_yearwindow_sweep as sweep
import compass_common as cc
import numpy as np
import rq1_eval

STACKS = ("cocoa_stack", "background_stack")
RENORM = "renormalised"  # TrainingRows.weights modes
RESTRICT = "full_set_rows"


@dataclass(frozen=True)
class TrainingSetup:
    """The training set-up of a sweep run (run_config.json)."""

    weighting: str  # "none" or "b1-shares"
    reference_shares: dict[str, dict[str, float]] | None  # as given to the run (unadjusted)
    drop_train_classes: list[str] | None  # class_slug names, sorted; None = every row

    def record(self) -> dict[str, Any]:
        return {
            "weighting": self.weighting,
            "weighting_reference_shares": self.reference_shares,
            "drop_train_classes": self.drop_train_classes,
        }


def parse_classes(text: str | None) -> list[str] | None:
    """'Galamsey, rubber' -> ['galamsey', 'rubber'] (cc.class_slug, sorted, unique)."""
    if text is None:
        return None
    out = sorted({cc.class_slug(c) for c in text.split(",") if c.strip()})
    if not out:
        raise SystemExit("give at least one class")
    return out


def check_cache(run_cfg: dict, cache: str | Path) -> None:
    """The cache fitted on must be the run's: same file name as run_config's
    dataset_cache and, when both record one, the same cache key (build_info)."""
    if not run_cfg.get("dataset_cache"):
        raise SystemExit("run_config has no dataset_cache; cannot check --cache against it")
    want = Path(str(run_cfg["dataset_cache"])).name
    if Path(cache).name != want:
        raise SystemExit(f"--cache {Path(cache).name} is not the run's dataset cache {want}")
    key_run = (run_cfg.get("build_info") or {}).get("cache_key")
    key_cache = sweep.read_cache_build_info(cache).get("cache_key") if key_run else None
    if key_run and key_cache and key_run != key_cache:
        raise SystemExit(f"--cache has cache key {key_cache}, the run {key_run}")


def resolve_seeds(
    run_cfg: dict, seed: int, head_seed: int | None, allow_override: bool
) -> tuple[int, int]:
    """(data seed, head seed) of the downstream fits. The data seed (CV folds, draws) must
    equal the run's "seed" and the head seed (head random_state; default: the run's
    head_seed, else its seed) the run's head_seed, unless allow_override
    (--allow-seed-override): the run's models are the reference."""
    run_seed = run_cfg.get("seed")
    run_head = run_cfg.get("head_seed", run_seed)
    head = run_head if head_seed is None else head_seed
    if head is None:
        head = seed
    if not allow_override:
        if run_seed is not None and seed != run_seed:
            raise SystemExit(
                f"--seed {seed} differs from the run's seed {run_seed} "
                "(--allow-seed-override to fit anyway)"
            )
        if run_head is not None and head != run_head:
            raise SystemExit(
                f"--head-seed {head} differs from the run's head_seed {run_head} "
                "(--allow-seed-override to fit anyway)"
            )
    return seed, int(head)


def setup_from_run(
    run_cfg: dict, drop_train_arg: str | None = None, cache: str | Path | None = None
) -> TrainingSetup:
    """The run's weighting and training drop. drop_train_arg (--drop-train-classes) is a
    check only: it must name the run's dropped classes, since the run's models are the
    reference of every paired difference. Refuses a run that is not class_weight balanced
    (the downstream heads are), a b1-shares run without its reference shares and, with
    `cache`, a cache that is not the run's (check_cache)."""
    if cache is not None:
        check_cache(run_cfg, cache)
    cw = run_cfg.get("class_weight", "balanced")
    if cw != "balanced":
        raise SystemExit(f"run class_weight is {cw!r}; the downstream heads are balanced only")
    weighting = run_cfg.get("weighting") or "none"
    shares = run_cfg.get("weighting_reference_shares")
    if weighting not in ("none", "b1-shares"):
        raise SystemExit(f"run weighting {weighting!r} unknown (none, b1-shares)")
    if weighting == "b1-shares" and not shares:
        raise SystemExit("run weighting b1-shares without weighting_reference_shares")
    if weighting == "none":
        shares = None
    run_drop = sorted(run_cfg.get("drop_train_classes") or []) or None
    if drop_train_arg is not None:
        want = parse_classes(drop_train_arg)
        if want != run_drop:
            raise SystemExit(
                f"--drop-train-classes {want} differs from the run's {run_drop}: the run's "
                "models are the reference, fit against a run with the same drop"
            )
    if run_drop and weighting != "b1-shares":
        raise SystemExit("run drops training classes without b1-shares weighting")
    return TrainingSetup(weighting, shares, run_drop)


def eval_drop(drop_arg: str | None, setup: TrainingSetup) -> list[str]:
    """--drop-classes (held-out classes, rq1_eval names): default = the training drop;
    'none' keeps every held-out class."""
    if drop_arg is None:
        return list(setup.drop_train_classes or [])
    if drop_arg.strip().lower() == "none":
        return []
    return rq1_eval.parse_drop_classes(drop_arg)


@dataclass
class TrainingRows:
    """Kept training rows (cocoa first, then background) of the training window."""

    X: np.ndarray  # (n, len(train) * D) float32
    y: np.ndarray  # int8, 1 = cocoa
    units: np.ndarray
    sources: np.ndarray
    groups: np.ndarray
    setup: TrainingSetup
    reference_shares: dict[str, dict[str, float]] | None  # adjusted for the drop
    train_class_drop: dict[str, Any] | None  # sweep's drop_info (classes, counts, shares)
    n_rows_cache: int
    max_rows: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. unit_attrs_json
    cache_index: np.ndarray | None = None  # row of each kept row in cocoa + background

    def restrict_weights(self, idx: np.ndarray) -> np.ndarray | None:
        """RESTRICT weights of the rows `idx` (positions in these rows; repeats allowed, so
        a row added twice, e.g. with the embeddings of a second window, keeps its full-set
        weight both times): the full-set row weights at idx, rescaled to mean 1 per class.
        None when unweighted."""
        if self.reference_shares is None:
            return None
        w = cc.b1_share_weights(self.y, self.sources, self.reference_shares)[idx]
        y = self.y[idx]
        for c in (0, 1):
            m = y == c
            if m.any():
                w[m] /= w[m].mean()
        return w

    def weights(self, mask: np.ndarray | None = None, mode: str = RENORM) -> np.ndarray | None:
        """b1-shares weights of the rows in `mask` (None = every row; None when
        unweighted). mode RENORM: the reference shares renormalised over the sources
        present in the rows (cc.b1_share_weights), so every present source keeps its
        reference share. mode RESTRICT: the full-set row weights of the rows, rescaled to
        mean 1 per class (one factor per class, as the balanced class weights expect), so
        a partly kept source weighs in proportion to its kept rows."""
        if self.reference_shares is None:
            return None
        if mask is None:
            return cc.b1_share_weights(self.y, self.sources, self.reference_shares)
        if mode == RENORM:
            return cc.b1_share_weights(self.y[mask], self.sources[mask], self.reference_shares)
        if mode != RESTRICT:
            raise ValueError(f"unknown weight mode {mode!r}")
        return self.restrict_weights(np.flatnonzero(mask))

    def record(self) -> dict[str, Any]:
        """The training block of a result JSON."""
        return {
            **self.setup.record(),
            "reference_shares_adjusted": self.reference_shares,
            "threshold": "OOF F1-max" + (", weighted F1" if self.reference_shares else ""),
            "n_rows_cache": self.n_rows_cache,
            "n_rows": len(self.y),
            "max_rows": self.max_rows,
        }


def _stack(cache: Path, key: str, z: Any) -> np.ndarray:
    """A memmap of an uncompressed stack, else the loaded member."""
    mm = cc.npz_member_memmap(cache, key)
    return mm if mm is not None else z[key]


def load_training_rows(
    cache: str | Path,
    years: list[int],
    train: list[int],
    setup: TrainingSetup,
    chunk: int = 500_000,
    max_rows: int | None = None,
    seed: int = 0,
    keep_attrs: bool = False,
    extra_rows: Any = None,
) -> TrainingRows:
    """The training rows of `cache` as the sweep's --fit-only fit sees them: the drop
    (sweep.train_class_drop on the cache's point classes), the adjusted reference shares,
    then the training-window slice of the kept rows through sweep.StackedRows. max_rows
    (quick tests only) keeps a random sorted subset of the kept rows (rng seed); the
    weights are then those of the subset. keep_attrs keeps unit_attrs_json in .extra.

    extra_rows(y_kept, sources_kept) -> int, when given, allocates one float32 buffer of
    n_kept + extra_rows rows, fills its first n_kept rows with the training window (the
    same values as the default path, filled chunk by chunk with fill_window) and returns
    X as a view of them; the whole buffer is .extra["buffer"] (u1_yearly_update keeps its
    target-window rows behind the base rows without a second copy)."""
    cache = Path(cache)
    with np.load(cache, allow_pickle=True) as z:
        parts = [_stack(cache, k, z) for k in STACKS]
        units, sources, groups = z["units"], z["sources"], z["groups"]
        attrs = z["unit_attrs_json"] if "unit_attrs_json" in z.files else None
    n_c = len(parts[0])
    n = n_c + len(parts[1])
    if not len(units) == len(sources) == len(groups) == n:
        raise SystemExit(f"{cache}: units/sources/groups out of step with the stacks")
    y_full = np.r_[np.ones(n_c, np.int8), np.zeros(n - n_c, np.int8)]
    keep = np.ones(n, bool)
    drop_info = None
    shares = setup.reference_shares
    if setup.drop_train_classes:
        keep, drop_info = sweep.train_class_drop(
            y_full, units, sources, sweep.point_classes({"unit_attrs_json": attrs}),
            setup.drop_train_classes,
        )  # fmt: skip
        if shares is not None:
            shares = sweep.adjust_reference_shares(shares, y_full, sources, keep)
            drop_info["reference_shares_adjusted"] = shares
    if max_rows and max_rows < int(keep.sum()):
        idx = np.flatnonzero(keep)
        sub = np.sort(np.random.default_rng(seed).choice(len(idx), max_rows, replace=False))
        keep = np.zeros(n, bool)
        keep[idx[sub]] = True
    rows = [
        None if keep[:n_c].all() else np.flatnonzero(keep[:n_c]),
        None if keep[n_c:].all() else np.flatnonzero(keep[n_c:]),
    ]
    extra: dict[str, Any] = {}
    n_keep = int(keep.sum())
    n_extra = 0 if extra_rows is None else int(extra_rows(y_full[keep], sources[keep]))
    D = parts[0].shape[2]
    buf = np.empty((n_keep + n_extra, len(train) * D), np.float32)
    X = buf[:n_keep] if n_extra else buf
    fill_window(parts, rows, years, train, X, chunk)
    if extra_rows is not None:
        extra["buffer"] = buf
    del parts
    cache_index = np.flatnonzero(keep)
    if not keep.all():  # rebind, so the full-length arrays are released
        y_full, units, sources, groups = (a[keep] for a in (y_full, units, sources, groups))
    del keep
    return TrainingRows(
        X=X,
        y=y_full,
        units=units,
        sources=sources,
        groups=groups,
        setup=setup,
        reference_shares=shares,
        train_class_drop=drop_info,
        n_rows_cache=n,
        max_rows=max_rows,
        extra={**extra, **({"unit_attrs_json": attrs} if keep_attrs else {})},
        cache_index=cache_index,
    )


def release_rows(p: np.ndarray, a: int, b: int) -> None:
    """Drop the mapped pages of rows [a, b) of a memory-mapped stack from this process
    (madvise MADV_DONTNEED on the np.memmap's mapping). They are clean file pages, so a later
    read maps them again from the file; values never change. Without this, a pass over a
    memory-mapped stack keeps every page it touched in the process's resident set (the
    OlmoEarth stacks: 71 GiB on top of the 33 GiB training window). No-op for arrays in
    memory, non-C-ordered or copy-on-write maps, or platforms without madvise."""
    mm = getattr(p, "_mmap", None)
    if (
        mm is None
        or not isinstance(p, np.memmap)
        or not p.flags.c_contiguous
        or not hasattr(mm, "madvise")
        or not hasattr(mmap, "MADV_DONTNEED")
        or getattr(p, "mode", "r") == "c"  # copy-on-write: DONTNEED would drop edits
        or b <= a
    ):
        return
    row = p.strides[0]
    # byte position of p[0] in the mapping (also right for views, which keep the parent's
    # offset attribute)
    pad = p.ctypes.data - np.frombuffer(mm, np.uint8).ctypes.data
    start = pad + a * row
    start -= start % mmap.PAGESIZE
    end = min(pad + b * row, len(mm))
    mm.madvise(mmap.MADV_DONTNEED, start, end - start)


def fill_window(
    parts: list[np.ndarray], rows: list[np.ndarray | None], years: list[int],
    window: list[int], out: np.ndarray, chunk: int = 500_000,
) -> None:  # fmt: skip
    """sweep.slice_window(StackedRows(parts, rows=rows), years, window) written chunk by
    chunk into `out` ((n, len(window) * D) float32), without a full-size temporary."""
    idx = np.array([years.index(y) for y in window])
    o = 0
    for p, r in zip(parts, rows, strict=True):
        n = len(p) if r is None else len(r)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            blk = p[a:b][:, idx, :] if r is None else p[r[a:b][:, None], idx]
            out[o + a : o + b] = blk.reshape(b - a, -1)
            del blk
            if r is None:
                release_rows(p, a, b)
            else:  # rows are sorted (np.flatnonzero)
                release_rows(p, int(r[a]), int(r[b - 1]) + 1)
        o += n
    if o != len(out):
        raise ValueError(f"out has {len(out)} rows, the rows give {o}")


def load_window_rows(
    cache: str | Path, years: list[int], window: list[int], cache_index: np.ndarray,
    chunk: int = 500_000, out: np.ndarray | None = None,
) -> np.ndarray:  # fmt: skip
    """The `window` slice (sweep.slice_window, the concat construction of a window input)
    of the cache rows `cache_index` (sorted rows of cocoa + background, as
    TrainingRows.cache_index), read through the memory-mapped stacks:
    (len(cache_index), len(window) * D) float32. With `out` (e.g. a block of a
    preallocated buffer) the rows are written there and `out` is returned."""
    cache = Path(cache)
    idx = np.asarray(cache_index, dtype=np.int64)
    if len(idx) and np.any(np.diff(idx) <= 0):
        raise ValueError("cache_index must be sorted and unique")
    with np.load(cache, allow_pickle=True) as z:
        parts = [_stack(cache, k, z) for k in STACKS]
    n_c = len(parts[0])
    rows = [idx[idx < n_c], idx[idx >= n_c] - n_c]
    if out is not None:
        fill_window(parts, rows, years, window, out, chunk)
        return out
    X = sweep.slice_window(sweep.StackedRows(parts, chunk=chunk, rows=rows), years, window)
    return np.asarray(X, dtype=np.float32)


def check_heads(run: Path, heads: list[str], train: list[int], summary: dict | None) -> dict:
    """Refuse heads the run folder has no concat model on `train` for (the reference
    models), or the rq1_eval summary has no reference share for. Returns head -> model."""
    found = {
        m["model"]: m
        for m in rq1_eval.awe.discover_models(run, set(heads))
        if m["mode"] == "concat" and list(m["years"]) == list(train)
    }
    missing = [h for h in heads if h not in found]
    if missing:
        raise SystemExit(
            f"{run} has no concat model on {train[0]}-{train[-1]} for heads {missing}; "
            "fit them in the run (sweep --models) or drop them from --heads"
        )
    if summary is not None:
        no_share = [h for h in heads if h not in (summary.get("reference_shares") or {})]
        if no_share:
            raise SystemExit(f"rq1_eval summary has no reference_shares for heads {no_share}")
    return found


def check_results_drop(summary: dict, dropped: list[str], where: str) -> None:
    """The rq1_eval results used for thresholds and shares must have dropped the same
    held-out classes as this script (data_paths "drop_classes")."""
    theirs = sorted((summary.get("data_paths") or {}).get("drop_classes") or [])
    if theirs != sorted(dropped):
        raise SystemExit(
            f"{where}: rq1_eval dropped held-out classes {theirs}, this run drops {dropped}; "
            "use the rq1_eval output of the same --drop-classes"
        )


def drop_holdout(hold: Any, dropped: list[str], chunk: int) -> dict | None:
    """rq1_eval.drop_classes on the held-out arrays (before build_sets), None without."""
    if not dropped:
        return None
    rq1_eval._log(f"Dropping the held-out units of the classes {dropped} ...")
    return rq1_eval.drop_classes(hold, dropped, chunk)


def provenance(rows: TrainingRows, dropped: list[str], class_drop: dict | None) -> dict:
    """Keys of a result JSON that p_aef_tessera.check_same_drop and seed_spread read
    (data_paths.drop_classes, train_class_drop.classes), as rq1_eval writes them."""
    train = rows.setup.drop_train_classes
    return {
        "data_paths": {"drop_classes": dropped or None},
        "class_drop": class_drop,
        "train_class_drop": rows.train_class_drop,
        "train_eval_drop_mismatch": sorted(train or []) != sorted(dropped),
        "training": rows.record(),
    }
