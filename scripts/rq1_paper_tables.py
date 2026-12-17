"""RQ1 paper tables, figures and LaTeX macros from the rq1_eval.py result files.

experiments.yaml provenance.paper_numbers: every RQ1 number in paper_srs/ comes from here.
Reads the output folder of scripts/rq1_eval.py (B1 run, --results):
    rq1_eval_summary.json     models index (config key per mode, head, training window),
                              composition per set, seeds, reference shares (AOI sample)
    <config_key>/<input>.json per model and input: sets/<set>/threshold_free (pixel AUROC,
                              AUPRC with 95% cluster-bootstrap CI), operating_points
                              (own_t_star, matched_area; primary unit row), mapped_share_at_t,
                              thresholds, unseen_years, delta_vs_reference
    head_comparison.json      paired head-versus-head deltas (bold rule)
    map_head_rule.json        the map head and its evidence
    holdout_cells.json        the held-out H3 cells
    kalischek_share_check.json, kalischek_band/{strata,field_sets,threshold_curve}.json
                              the Kalischek comparison numbers (macros only)
plus, when present, the same layout for the ceiling run (--ceiling-dir, T4: train and test
2023-2025) and the TESSERA run (--tessera-dir). Without them their cells are written as
\\rqOnePending and a warning is printed.

Writes under --paper:
    tables/rq1_windows.tex          tab:rq1-windows, main table: map head and lr, blocks field
                                    sets / COLD-CI / map-derived background, training window,
                                    forward windows, ceiling row
    tables/rq1_windows_heads.tex    tab:rq1-windows-heads, all four heads, field sets
    tables/rq1_windows_ghana.tex    tab:rq1-windows-ghana, all four heads, Ghana set
    tables/rq1_windows_coldci.tex   tab:rq1-windows-coldci, all four heads, COLD-CI set
    tables/rq1_years.tex            tab:rq1-years, single-year model per year (main layout)
    tables/rq1_years_heads.tex      tab:rq1-years-heads, single-year model, all four heads
    tables/rq1_single_year.tex      tab:rq1-single-year-probe, x3 probe (out of distribution)
    tables/rq1_windows_tessera.tex  tab:rq1-windows-tessera, TESSERA rows (main layout)
    tables/rq1_years_tessera.tex    tab:rq1-years-tessera, TESSERA single-year model (main layout)
    tables/rq1_pair.tex             tab:rq1-pair, paired AEF - TESSERA on the common test sites
                                    (map head, training and last window; --p-dir)
    tables/rq1_young_farm.tex       tab:rq1-young-farm, T3 before/after rows (--t3-dir)
    tables/rq1_calibration.tex      tab:rq1-calibration, T7 per window and year (--t7-dir)
    figures/rq1_reliability.pdf, rq1_mean_prob_shift.pdf  copied from --t7-dir
    figures/rq1_windows.pdf         AUROC and primary unit detection at t* per window
    figures/rq1_years.pdf           the same for the single-year model per year
    tables/rq3_transfer.tex, figures/rq3_ladder.pdf   tab:rq3-transfer, fig:rq3-ladder (--x2-dir)
    tables/rq3_transfer_tessera.tex tab:rq3-transfer-tessera, the same table for the TESSERA
                                    run (--x2-tessera-dir; the ladder figure stays AEF only)
    tables/rq4_provenance.tex, figures/rq4_labels.pdf, rq4_labels_matched.pdf
                                    tab:rq4-provenance, fig:rq4-labels, fig:rq4-labels-matched
                                    (--l-dir merged with --l-ext-dir)
    tables/rq4_provenance_tessera.tex  tab:rq4-provenance-tessera (--l-tessera-dir); with that
                                    result both rq4_labels figures also carry the TESSERA
                                    curve of the map head (L1 only, own colour and marker)
    results_all.tex                 \\newcommand macros for every number (the catalogue)
    results.tex                     only the macros main.tex and tables/*.tex use (the full
                                    set exceeds the TeX string pool; used_macros stops when
                                    the text uses a name the run does not define)

Runs without the MLP (OPTIONAL_HEADS; the MLP is fitted last and added with
scripts/merge_heads.py): the MLP blocks are left out of the head tables (captions say
"all three" and "MLP: pending."), its cost rows read pending, and every MLP macro the full
run would define is written as \\rqOnePending, so the paper builds unchanged. With the MLP
the output is the same as before. Missing lr, rf or xgb models still stop the script.

The TESSERA X2 and label results are optional: absent, they are skipped with a printed note
and every other output is unchanged. Present, they must come from the TESSERA run of
--tessera-dir (run folder, cache, reference shares, study-area sample) and repeat the AEF
protocol (configs, ladder fractions and seeds, label seeds, windows, bootstrap, equal n,
heads), or the script stops (check_x2_tessera, check_l_tessera).

Every value is read from the result files; a missing key or a null where a number is needed
raises ResultError (no defaults). Formatting: AUROC/AUPRC 3 decimals; rates and shares in
whole percent (one decimal under 1%); thresholds 3 decimals (t*) or 2 (0.01 map grid).

Macro names: \\rqOne<Metric><Head><Set><Input><Op><Bound>
    Metric  Auroc Auprc Det (primary unit detection) Com (primary unit commission)
            Com<Class> (share of class units called cocoa) Share (mapped share, AOI sample)
            ThrMa DeltaAuroc DeltaDet DeltaCom (vs the reference input) AurocDiff<A>Minus<B>
            every rate difference in percentage points (DeltaDet, DeltaCom, also \\rqTwoKal) has
            a one-decimal twin <name>OneDec, <name>OneDecLo, <name>OneDecHi
    Head    Lr Rf Xgb Mlp
    Set     empty = field sets; Ghana, Coldci, Cssvd, MapBg
    Input   WinNineteenTwentyOne ... WinTwentyThreeTwentyFive (window model),
            YearNineteen ... YearTwentyFive (single-year model), ProbeNineteen ... (x3 probe),
            Ceil (ceiling run, train and test 2023-2025)
    Op      Ts (own t*) or Ma (matched area); Bound Lo or Hi (95% interval)
    TESSERA macros carry the prefix \\rqOneTessera (windows, Year<..> single-year model, TStar,
    RefShare); \\rqTwoComTessera<Class><Head><Win><Op> the TESSERA per-class rates of
    tab:rq2-commission (own test sites, not paired).
    \\rqOnePair<Aef|Tess|Delta><Auroc|Det|Com><Head><Set><Win><Op> from --p-dir
    (scripts/p_aef_tessera.py): paired AEF minus TESSERA on the common test sites, site AUROC
    on the unit mean probability and site rates; see pair_macros.
    \\rqOneTraj... from --trajectory (young-farm trajectory check, pooled single-year xgb per AOI
    stratum): TrajMean<Stratum|Control|Aoi><Year>, TrajD<TwentyFiveNineteen|TwentyFiveTwentyOne>,
    TrajRise/TrajFall (share rising/falling by more than 0.2, 2021 to 2025), TrajStep, TrajN.
    \\rqTwoKal... from --e4 (E4, Kalischek map on the B1 held-out units):
    <Metric><Product><Set><Op>, Product empty = Kalischek, OursWin<a><b> = our xgb window model;
    Op SixtyFive (Kalischek at 0.65), Ma, Ts; DeltaDet/DeltaCom/DeltaAuroc/Verdict<Comparison>
    with Comparison Ma or Ts (2019-2021 window) or WinTwentyThreeTwentyFive<Ma|Ts>.
    \\rqOneYf... from --t3-dir (young-farm units removed): Yf<Metric><Head><Set><Win><Op><Before|After>,
    YfDiff... = after minus before (not paired, point only), YfRemoved..., YfTrainFlag..., YfFlagged....
    \\rqOneCal... from --t7-dir: Cal<Ece|MeanPCocoa|MeanPBackground|Brier><Head><Set><Win|Year>.
    \\rqOneTessMaps... from --t1-tessera-dir (AEF vs TESSERA vs Kalischek maps on common
    study-area pixels): <Aef|Tess|Kal>Share<Win>, <Aef|Tess>ShareMa<Win>, Agree<Win>,
    AgreeMa<Win>, Both/AefOnly/TessOnly<Win>, AgreeKal<Aef|Tess><Win>, ExclShare<Win>,
    NPixels<Win>, MaxDiff<Tile|Aef|Tess><Win>, TStar<Aef|Tess>, TMa<Aef|Tess><Win>,
    Zoom<Site>Valid<TessTrain|TessFwd>.
    \\rqThree... from --x2-dir (rq3_macros: per config, head, window and set, ladder rung
    means); \\rqThreeTess... the same names for the TESSERA run (--x2-tessera-dir).
    \\rqFourL... from --l-dir (rq4_labels_macros: pools, per config, L1/L3 seed means);
    \\rqFourTess... the same names for the TESSERA run (--l-tessera-dir).
    \\studyAreaKmSq (land of both countries inside the AEF tile rasters), \\studyArea<West|East|
    South|North> (tile-union bounds, degrees) and \\tileAreaKmSq (tile-raster union) from
    data/results/aef_manifest.json and the country boundary file.

Usage:
    uv run python scripts/rq1_paper_tables.py --results data/results/B1_aef \\
        --ceiling-dir data/results/T4_aef --tessera-dir data/results/B1_tessera --paper paper_srs \\
        --x2-tessera-dir data/results/X2_transfer_tessera \\
        --l-tessera-dir data/results/L_labels_tessera
(all of these are the defaults; every other input folder has a default too, see --help)

Three-product set-up (AEF, TESSERA, OlmoEarth; G runs, mining sites out): a separate build
with every source in a YAML file and its own outputs (results_v2.tex, tables_v2/), see
scripts/paper_tables_v2.py:
    uv run python scripts/rq1_paper_tables.py v2 --sources paper_srs/results_v2_sources.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import compass_common as cc
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import yaml

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO / "experiments.yaml"

HEADS = ("lr", "rf", "xgb", "mlp")
# Heads a B1 run may lack until their runs are merged in (scripts/merge_heads.py): the MLP
# runs last (OlmoEarth v1.3 plan, C2.7). Without them their rows are left out of the
# tables and their macros are written as \rqOnePending, so the paper still builds.
OPTIONAL_HEADS = ("mlp",)
HEAD_NAME = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP"}
HEAD_TOKEN = {"lr": "Lr", "rf": "Rf", "xgb": "Xgb", "mlp": "Mlp"}
SET_TOKEN = {"field_sets": "", "ghana": "Ghana", "coldci": "Coldci", "cssvd": "Cssvd"}
SET_TOKEN["map_derived"] = "MapBg"
OPS = (("own_t_star", "Ts"), ("matched_area", "Ma"))
PENDING = r"\rqOnePending"
PENDING_DEF = r"\providecommand{\rqOnePending}{\textit{pending}}"

# Validated categorical palette (slots 1-4, light mode), markers as the second channel.
STYLE = {
    "lr": ("#2a78d6", "o"),
    "rf": ("#eb6834", "s"),
    "xgb": ("#1baf7a", "D"),
    "mlp": ("#eda100", "^"),
}


LOSS_TOK = {
    "no loss": "None",
    "2001-2012": "OneTwelve",
    "2013-2018": "ThirteenEighteen",
    "2019-2021": "NineteenTwentyOne",
    "2022-2024": "TwentyTwoTwentyFour",
}


KAL_BIN_TOK = {
    "0-0.02": "ZeroTwo",
    "0.02-0.2": "TwoTwenty",
    "0.2-0.4": "TwentyForty",
    "0.4-0.65": "FortySixtyFive",
}
LABEL_TOK = {
    "ghana_cocoa": "GhanaCocoa",
    "ghana_other_land_uses": "GhanaOther",
    "coldci_cocoa": "ColdciCocoa",
    "coldci_background": "ColdciBackground",
    "cssvd": "Cssvd",
}


class ResultError(KeyError):
    """A key the paper needs is missing or null in a result file."""

    def __str__(self) -> str:
        return str(self.args[0])


# ---------------------------------------------------------------------------- reading


def verdict_label(v: str) -> str:
    """Paper label of an e4_kalischek_units.verdict: the pre-registered labels say "units",
    the paper says test sites, and "comparable" is printed as "no clear difference on these
    test sites" (glossary decision Q33: intervals that include zero do not show equivalence)."""
    if v == "comparable":
        return "no clear difference on these test sites"
    if v not in ("higher on these units", "lower on these units"):
        raise ResultError(f"unknown Kalischek verdict {v!r}")
    return v.replace("units", "test sites")


def req(d: Any, *path: str, src: str) -> Any:
    """d[path[0]][path[1]]...; raises ResultError naming the file and key if absent or null."""
    cur = d
    for i, k in enumerate(path):
        if not isinstance(cur, dict) or k not in cur:
            raise ResultError(f"{src}: missing key {'/'.join(path)} (at {path[i]!r})")
        cur = cur[k]
    if cur is None:
        raise ResultError(f"{src}: key {'/'.join(path)} is null")
    return cur


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise ResultError(f"missing result file {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


@dataclass
class Res:
    """One <config_key>/<input>.json."""

    data: dict
    src: str

    def get(self, *path: str) -> Any:
        return req(self.data, *path, src=self.src)

    def set(self, set_key: str) -> dict:
        return self.get("sets", set_key)

    def level(self, set_key: str) -> str:
        return req(self.set(set_key), "primary_level", src=self.src)

    def auc(self, set_key: str, metric: str = "auroc") -> tuple[float, float, float]:
        tf = req(self.set(set_key), "threshold_free", "pixel", src=self.src)
        lo, hi = req(tf, "ci95", metric, src=self.src)
        return req(tf, "point", metric, src=self.src), _num(lo, self.src), _num(hi, self.src)

    def rate(self, set_key: str, op: str, metric: str) -> tuple[float, float, float]:
        row = req(self.set(set_key), "operating_points", op, self.level(set_key), src=self.src)
        lo, hi = req(row, "ci95", metric, src=self.src)
        return req(row, "point", metric, src=self.src), _num(lo, self.src), _num(hi, self.src)

    def wilson(self, set_key: str, op: str, metric: str) -> tuple[float, float, float]:
        row = req(self.set(set_key), "operating_points", op, self.level(set_key), src=self.src)
        lo, hi = req(row, "wilson95", "ci95", metric, src=self.src)
        return req(row, "point", metric, src=self.src), _num(lo, self.src), _num(hi, self.src)

    def classes(self, set_key: str, op: str) -> dict[str, tuple[float, float, float]]:
        row = req(self.set(set_key), "operating_points", op, self.level(set_key), src=self.src)
        pc = req(row, "per_class_called_cocoa", src=self.src)
        out = {}
        for cls, v in pc.items():
            lo, hi = req(v, "ci95", src=self.src)
            out[cls] = (req(v, "point", src=self.src), _num(lo, self.src), _num(hi, self.src))
        return out

    def delta(self, set_key: str, *path: str) -> tuple[float, float, float]:
        d = req(self.set(set_key), "delta_vs_reference", "delta", *path, src=self.src)
        lo, hi = req(d, "ci95", src=self.src)
        return req(d, "point", src=self.src), _num(lo, self.src), _num(hi, self.src)

    def share(self, op: str) -> float:
        return self.get("mapped_share_at_t", op)

    def threshold(self, op: str) -> float:
        return self.get("thresholds", op)

    def unseen(self) -> int:
        return int(self.get("unseen_years"))


def _num(x: Any, src: str) -> float:
    if x is None:
        raise ResultError(f"{src}: null interval bound")
    return float(x)


class Run:
    """One rq1_eval.py output folder."""

    def __init__(self, root: Path, name: str) -> None:
        self.root = root
        self.name = name
        self.summary_path = root / "rq1_eval_summary.json"
        self.summary = load_json(self.summary_path)
        self.src = rel(self.summary_path)
        self.models = req(self.summary, "models", src=self.src)
        self._res: dict[tuple[str, str], Res] = {}
        self._hc: dict | None = None

    def get(self, *path: str) -> Any:
        return req(self.summary, *path, src=self.src)

    def config_key(self, mode: str, head: str, train: list[int]) -> str:
        hits = [
            k
            for k, m in self.models.items()
            if m.get("mode") == mode
            and m.get("head") == head
            and list(m.get("train_window", [])) == list(train)
        ]
        if len(hits) != 1:
            raise ResultError(
                f"{self.src}: {len(hits)} models for mode={mode} head={head} train={train}"
            )
        return hits[0]

    def result(self, mode: str, head: str, train: list[int], input_key: str) -> Res:
        cfg = self.config_key(mode, head, train)
        if (cfg, input_key) not in self._res:
            path = self.root / cfg / f"{input_key}.json"
            self._res[cfg, input_key] = Res(load_json(path), rel(path))
        return self._res[cfg, input_key]

    def head_comparison(self) -> dict:
        if self._hc is None:
            self._hc = load_json(self.root / "head_comparison.json")
        return self._hc

    def composition(self, set_key: str) -> dict:
        return self.get("composition", set_key)


def optional_run(root: Path | None, name: str) -> Run | None:
    if root is None or not (root / "rq1_eval_summary.json").is_file():
        print(
            f"WARNING: {name} results not found ({root or 'no directory given'}); "
            f"its cells are written as {PENDING}",
            file=sys.stderr,
        )
        return None
    return Run(root, name)


# ---------------------------------------------------------------------------- formatting


def f_auc(x: float) -> str:
    return f"{x:.3f}"


def f_pct(x: float) -> str:
    """Rate in [0, 1] as percent: whole percent, one decimal under 1%."""
    p = 100.0 * x
    if p == 0:
        return "0"
    if abs(p) < 1:
        return f"{p:.1f}"
    return f"{p:.0f}"


def f_pct_tex(x: float) -> str:
    return f_pct(x) + r"\%"


def f_signed_auc(x: float) -> str:
    return rf"\ensuremath{{{x:+.3f}}}"


def f_signed_pp(x: float) -> str:
    """Rate difference in percentage points (whole, one decimal under 1)."""
    p = 100.0 * x
    s = f"{p:+.1f}" if abs(round(p, 1)) < 1 and p != 0 else f"{p:+.0f}"
    return rf"\ensuremath{{{s}}}"


def f_signed_pp1(x: float) -> str:
    """Rate difference in percentage points, one decimal (the OneDec macro variants)."""
    return rf"\ensuremath{{{100.0 * x:+.1f}}}"


def f_int(n: int) -> str:
    return f"{int(n):,}"


def f_auc_ci(v: tuple[float, float, float], bold: bool = False, stacked: bool = True) -> str:
    """Point value with its 95% interval, stacked below (narrow) or inline."""
    p = f_auc(v[0])
    if bold:
        p = rf"\textbf{{{p}}}"
    ci = rf"{{\tiny[{f_auc(v[1])}, {f_auc(v[2])}]}}"
    if not stacked:
        return f"{p} {ci}"
    return rf"\begin{{tabular}}[t]{{@{{}}l@{{}}}}{p}\\[-2pt]{ci}\end{{tabular}}"


def range_tex(a: int, b: int) -> str:
    return f"{a}--{b}"


_ONES = [
    "Zero",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Eleven",
    "Twelve",
    "Thirteen",
    "Fourteen",
    "Fifteen",
    "Sixteen",
    "Seventeen",
    "Eighteen",
    "Nineteen",
]
_TENS = {2: "Twenty", 3: "Thirty", 4: "Forty", 5: "Fifty", 6: "Sixty", 7: "Seventy"}
_TENS |= {8: "Eighty", 9: "Ninety"}


def words(n: int) -> str:
    """0..99 as a CamelCase word for macro names."""
    if not 0 <= n < 100:
        raise ValueError(n)
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return _TENS[t] + (_ONES[o] if o else "")


def year_tok(y: int) -> str:
    return words(y % 100)


def window_tok(a: int, b: int) -> str:
    return f"Win{year_tok(a)}{year_tok(b)}"


def t_tok(t: float) -> str:
    """Threshold 0.65 -> SixtyFive."""
    return words(round(100 * t))


def _digits(m: re.Match) -> str:
    n = int(m.group())
    return words(n) if n < 100 else "".join(words(int(c)) for c in m.group())


def class_tok(name: str) -> str:
    """'open_degraded_forest' -> OpenDegradedForest; digit runs as words (ge065 -> GeSixtyFive)."""
    parts = re.split(r"[^A-Za-z0-9]+|(?<=[A-Za-z])(?=[0-9])", name)
    return "".join(re.sub(r"[0-9]+", _digits, p[:1].upper() + p[1:]) for p in parts if p)


# ---------------------------------------------------------------------------- design


@dataclass
class Design:
    train: list[int]
    forward: list[list[int]]
    ceiling: list[int]
    heads: list[str]
    years: list[int]
    pending_heads: list[str] = field(default_factory=list)  # OPTIONAL_HEADS the run lacks

    @property
    def windows(self) -> list[list[int]]:
        return [self.train, *self.forward]

    def unseen(self, w: list[int], train: list[int] | None = None) -> int:
        tr = set(win_years(train if train is not None else self.train))
        return sum(1 for y in win_years(w) if y not in tr)


def read_design(spec_path: Path, run: Run) -> Design:
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    src = rel(spec_path)
    p = req(spec, "protocol", src=src)
    train = list(req(p, "training_window", src=src))
    fw = [list(w) for w in req(p, "forward_windows", src=src)]
    ceiling = list(req(p, "ceiling_window", src=src))
    heads = list(req(p, "heads", src=src))
    if sorted(heads) != sorted(HEADS):
        raise ResultError(f"{src}: protocol.heads {heads} != {list(HEADS)}")
    years = list(run.get("cached_years"))
    have = run_heads(run)
    absent = [h for h in HEADS if h not in have]
    required = [h for h in absent if h not in OPTIONAL_HEADS]
    if required:
        raise ResultError(f"{run.src}: no models for the head(s) {required}")
    if absent:
        print(
            f"WARNING: {run.src} has no {', '.join(absent)} models; their rows are left out "
            f"and their macros are written as {PENDING}",
            file=sys.stderr,
        )
    # windows as [a, b] in the spec; expand to [a..b]
    return Design(
        train=[train[0], train[-1]] if len(train) > 2 else train,
        forward=fw,
        ceiling=ceiling,
        heads=[h for h in HEADS if h in have],
        years=years,
        pending_heads=absent,
    )


def run_heads(run: Run | None) -> set[str]:
    """The heads with at least one model in the run (empty for None)."""
    return set() if run is None else {str(m.get("head")) for m in run.models.values()}


def heads_word(d: Design) -> str:
    """'four' with every head, 'three' while the MLP is pending (captions)."""
    return words(len(d.heads)).lower()


def pending_note(d: Design) -> str:
    """Caption sentence naming the heads not fitted yet (empty with every head)."""
    if not d.pending_heads:
        return ""
    return f"{', '.join(HEAD_NAME[h] for h in d.pending_heads)}: pending. "


AEF_MANIFEST = REPO / "data/results/aef_manifest.json"
COUNTRY_BOUNDARY = cc.COUNTRY_BOUNDARY_GPKG  # data_paths.yaml key country_boundary_gpkg


TESSERA_COVERAGE = REPO / "data/tessera/dclimate_coverage_aoi.json"
TESSERA_VARIANT_COMPARE = REPO / "data/tessera/variant_compare_20261007_012500/compare.json"


def tessera_coverage_macros(m: Macros) -> str:
    """Limitations "Sentinel-1 record" and "TESSERA coverage": input statistics of the TESSERA
    v1.1 dClimate store on a fixed sample of land windows in the study area, 2020-2025
    (scripts/tessera_dclimate_coverage.py), and the dClimate coverage of the forest negatives
    of the earlier 30NVN benchmark in 2025 (scripts/tessera_variant_compare.py)."""
    cov = load_json(TESSERA_COVERAGE)
    src = rel(TESSERA_COVERAGE)
    py = req(cov, "per_year", src=src)
    years = sorted(int(y) for y in py)
    if years != list(range(2020, 2026)):
        raise ResultError(f"{src}: expected the years 2020-2025, found {years}")

    def per(key: str) -> dict[int, float]:
        return {y: float(req(py, str(y), key, src=src)) for y in years}

    radar_free = per("radarfree_of_embedded_pct")
    if any(v > 0 for v in radar_free.values()):
        raise ResultError(f"{src}: embedded pixels without radar input, the text says none")
    s1 = per("mean_s1_obs")
    land = per("unembedded_land_pct")
    tree = per("unembedded_tree_pct")
    m.group(
        f"TESSERA dClimate input statistics, study-area window sample ({src})", prefix="tesseraCov"
    )
    m.add("Windows", f_int(req(cov, "windows", src=src)))
    m.add("WindowPx", str(req(cov, "window_px", src=src)))
    m.add("SOneObsTwentyTwentyOne", f"{np.mean([s1[2020], s1[2021]]):.0f}")
    m.add("SOneObsSingleMin", f"{min(s1[y] for y in (2022, 2023, 2024)):.0f}")
    m.add("SOneObsSingleMax", f"{max(s1[y] for y in (2022, 2023, 2024)):.0f}")
    m.add("SOneObsTwentyFive", f"{s1[2025]:.0f}")
    m.add("UnembLandMin", f"{min(land.values()):.1f}" + r"\%")
    m.add("UnembLandMax", f"{max(land.values()):.1f}" + r"\%")
    m.add("UnembLandTwentyFive", f"{land[2025]:.1f}" + r"\%")
    m.add("UnembTreeMin", f"{min(tree.values()):.1f}" + r"\%")
    m.add("UnembTreeMax", f"{max(tree.values()):.1f}" + r"\%")
    cmp_ = load_json(TESSERA_VARIANT_COMPARE)
    csrc = rel(TESSERA_VARIANT_COMPARE)
    neg = float(req(cmp_, "coverage_per_year", "dclimate", "neg", "2025", src=csrc))
    m.add("ForestNegUnembTwentyFive", f"{100 * (1 - neg):.1f}" + r"\%")
    return f"{src}, {csrc}"


def study_area_macros(m: Macros, spec_path: Path) -> str:
    """The study area as the study-area sample and the maps see it.

    \\tileAreaKmSq: geodesic area (WGS84 ellipsoid) of the union of the AEF tile rasters
    (the distinct tiles of data/results/aef_manifest.json, spec data.tile_duplicates left
    out). The rasters are full MGRS tiles (109.8 km with the overlap strip); the AOI
    gpkg on the share holds 100 km boxes, which the sample and the maps do not use.
    \\studyAreaKmSq: geodesic area of the land of Cote d'Ivoire and Ghana (Natural Earth
    admin-0, the country file of the study-area sample) inside that union, the area the
    study-area sample and the mapped cocoa area refer to. Both rounded to 1,000 km2.
    \\studyAreaWest/East/South/North: bounds of the tile union in degrees."""
    import geopandas as gpd
    from pyproj import Geod
    from shapely.geometry import box
    from shapely.ops import unary_union

    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    dup = set((req(spec, "data", src=rel(spec_path)).get("tile_duplicates") or {}).keys())
    m.group(
        f"Study area: AEF tile rasters ({rel(AEF_MANIFEST)}) and the land of Cote d'Ivoire "
        f"and Ghana inside them ({rel(COUNTRY_BOUNDARY)}); geodesic areas, WGS84",
        prefix="studyArea",
    )
    boxes: dict[str, Any] = {}
    for f in load_json(AEF_MANIFEST)["files"]:
        if f["tile"] in dup or f["tile"] in boxes:
            continue
        a, _, x0, _, e, y0 = f["transform"][:6]
        boxes[f["tile"]] = box(x0, y0 + e * f["height"], x0 + a * f["width"], y0)
    tiles = unary_union(list(boxes.values()))
    land = unary_union(
        [gpd.read_file(COUNTRY_BOUNDARY, layer=c).to_crs(4326).union_all() for c in ("civ", "gha")]
    )
    geod = Geod(ellps="WGS84")

    def km2(g: Any) -> str:
        return f_int(round(abs(geod.geometry_area_perimeter(g)[0]) / 1e6 / 1000) * 1000)

    m.add("KmSq", km2(tiles.intersection(land)))
    w, s, e_, n = tiles.bounds
    m.add("West", f"{abs(w):.2f}")
    m.add("East", f"{abs(e_):.2f}")
    m.add("South", f"{abs(s):.2f}")
    m.add("North", f"{abs(n):.2f}")
    m.group(
        f"Union of the {len(boxes)} distinct AEF tile rasters ({rel(AEF_MANIFEST)})",
        prefix="tileArea",
    )
    m.add("KmSq", km2(tiles))
    return f"{rel(AEF_MANIFEST)}, {rel(COUNTRY_BOUNDARY)}"


def win_years(w: list[int]) -> list[int]:
    return list(range(w[0], w[-1] + 1))


def win_key(w: list[int]) -> str:
    return f"window_{w[0]}-{w[-1]}"


# ---------------------------------------------------------------------------- rows


@dataclass
class Row:
    """One table row: a label, the extra column, and the result per head (None = pending)."""

    label: str
    extra: str
    results: dict[str, Res | None]
    bold_ctx: tuple[Run, str, str] | None  # (run, head_comparison group, input key)
    is_ceiling: bool = False


def window_rows(run: Run | None, ceiling: Run | None, d: Design, with_ceiling: bool) -> list[Row]:
    rows = []
    train = win_years(d.train)
    group = f"concat_{d.train[0]}-{d.train[-1]}"
    for w in d.windows:
        key = win_key(w)
        res = {h: run.result("concat", h, train, key) if run else None for h in d.heads}
        extra = str(next(iter(res.values())).unseen()) if run else str(d.unseen(w))
        if run:
            for r in res.values():
                if r is not None and r.unseen() != int(extra):
                    raise ResultError(f"{r.src}: unseen_years differs between heads")
        rows.append(Row(range_tex(w[0], w[-1]), extra, res, (run, group, key) if run else None))
    if with_ceiling:
        cw = win_years(d.ceiling)
        key = win_key(d.ceiling)
        res = {h: ceiling.result("concat", h, cw, key) if ceiling else None for h in d.heads}
        extra = str(next(iter(res.values())).unseen()) if ceiling else str(d.unseen(cw, cw))
        cgroup = f"concat_{d.ceiling[0]}-{d.ceiling[-1]}"
        rows.append(
            Row(
                range_tex(d.ceiling[0], d.ceiling[-1]) + " (ceiling)",
                extra,
                res,
                (ceiling, cgroup, key) if ceiling else None,
                is_ceiling=True,
            )
        )
    return rows


def year_rows(run: Run | None, d: Design, mode: str) -> list[Row]:
    """One row per year; run None (pooled mode only) gives pending rows."""
    train = win_years(d.train)
    rows = []
    group = f"{mode}_{d.train[0]}-{d.train[-1]}"
    if run is None and mode != "pooled":
        raise ValueError("pending year rows exist only for the single-year model")
    for y in d.years:
        key = f"pooled_{y}" if mode == "pooled" else f"single_year_x3_{y}"
        res = {h: run.result(mode, h, train, key) if run else None for h in d.heads}
        if mode == "pooled":
            extra = "yes" if y in train else "no"
        else:
            extra = str(next(iter(res.values())).unseen())
        rows.append(Row(str(y), extra, res, (run, group, key) if run else None))
    return rows


def bold_head(row: Row, set_key: str) -> str | None:
    """Head with the highest pixel AUROC whose paired interval to every other head excludes 0."""
    if row.bold_ctx is None or any(r is None for r in row.results.values()):
        return None
    run, group, key = row.bold_ctx
    pts = {h: r.auc(set_key)[0] for h, r in row.results.items() if r is not None}
    best = max(pts, key=lambda h: pts[h])
    hc = run.head_comparison()
    src = rel(run.root / "head_comparison.json")
    for h in pts:
        if h == best:
            continue
        lo, _hi = req(
            hc,
            "groups",
            group,
            "sets",
            set_key,
            "inputs",
            key,
            f"{best}_minus_{h}",
            "delta",
            "threshold_free",
            "pixel",
            "auroc",
            "ci95",
            src=src,
        )
        if _num(lo, src) <= 0:
            return None
    return best


# ---------------------------------------------------------------------------- tables


BLOCKS = (
    ("field_sets", "Field-survey sets: Ghana farms, Ghana non-cocoa sites, CSSVD plots"),
    ("coldci", "COLD-CI set (circular by construction, an upper bound)"),
    ("map_derived", "Map-derived non-cocoa samples in held-out blocks (false positives only)"),
)


def _rate_cells(r: Res | None, set_key: str, kinds: Iterable[str]) -> list[str]:
    out = []
    for kind in kinds:
        metric = {"det": "recall", "com": "fpr"}[kind]
        for op, _ in OPS:
            if r is None:
                out.append(PENDING)
            elif kind == "det" and set_key == "map_derived":
                out.append("--")
            else:
                out.append(f_pct(r.rate(set_key, op, metric)[0]))
    return out


def header_comment(sources: Iterable[str], git: str) -> str:
    today = dt.date.today().isoformat()
    return (
        f"% Generated by scripts/rq1_paper_tables.py from {', '.join(sources)} "
        f"on {today}, git {git}; do not edit by hand."
    )


def main_layout_table(
    blocks: list[tuple[str, str, list[Row]]],
    heads: list[str],
    *,
    first_col: str,
    extra_col: tuple[str, str],
    label: str,
    caption: str,
    header: str,
) -> str:
    """Rows = blocks x rows; per head: AUROC [CI], Det t*/AM, FPR t*/AM, mapped area t*."""
    per = 6
    ncol = 2 + per * len(heads)
    lines = [
        header,
        PENDING_DEF,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}ll" + ("lrrrrr" * len(heads)) + "@{}}",
        r"\toprule",
    ]
    top = [" ", " "]
    rules = []
    for i, h in enumerate(heads):
        c0 = 3 + i * per
        top.append(rf"\multicolumn{{{per}}}{{c}}{{{HEAD_NAME[h]}}}")
        rules.append(rf"\cmidrule(lr){{{c0}-{c0 + per - 1}}}")
    lines.append(" & ".join(top) + r" \\")
    lines.append("".join(rules))
    mid = [" ", " "]
    rules = []
    for i, _h in enumerate(heads):
        c0 = 3 + i * per
        mid += [
            " ",
            r"\multicolumn{2}{c}{Det.}",
            r"\multicolumn{2}{c}{FPR}",
            "Area",
        ]
        rules.append(rf"\cmidrule(lr){{{c0 + 1}-{c0 + 2}}}\cmidrule(lr){{{c0 + 3}-{c0 + 4}}}")
    lines.append(" & ".join(mid) + r" \\")
    lines.append("".join(rules))
    bot = [first_col, extra_col[0]]
    for _h in heads:
        bot += [r"AUROC", r"$t^{*}$", "AM", r"$t^{*}$", "AM", r"$t^{*}$"]
    lines.append(" & ".join(bot) + r" \\")
    lines.append(r"\midrule")
    for bi, (set_key, title, rows) in enumerate(blocks):
        if bi:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for row in rows:
            if row.is_ceiling:
                lines.append(r"\addlinespace[1pt]")
            bold = bold_head(row, set_key) if set_key != "map_derived" else None
            cells = [row.label, row.extra]
            for h in heads:
                r = row.results[h]
                if r is None:
                    cells.append(rf"\multicolumn{{{per}}}{{c}}{{{PENDING}}}")
                    continue
                if set_key == "map_derived":
                    cells.append("--")
                else:
                    cells.append(f_auc_ci(r.auc(set_key), bold=(bold == h)))
                cells += _rate_cells(r, set_key, ("det", "com"))
                if bi == 0:
                    cells.append(f_pct(r.share("own_t_star")))
                else:
                    cells.append("")
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def heads_layout_table(
    set_key: str,
    rows: list[Row],
    heads: list[str],
    *,
    first_col: str,
    extra_col: str,
    label: str,
    caption: str,
    header: str,
) -> str:
    """Head as outer row block; columns AUROC, AUPRC, Det t*/MA, Com t*/MA, Share t*/MA."""
    ncol = 10
    lines = [
        header,
        PENDING_DEF,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}llllrrrrrr@{}}",
        r"\toprule",
        r" & & & & \multicolumn{2}{c}{Det.} & \multicolumn{2}{c}{FPR} & "
        r"\multicolumn{2}{c}{Mapped cocoa area} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        rf"{first_col} & {extra_col} & AUROC & AUPRC & $t^{{*}}$ & AM & "
        r"$t^{*}$ & AM & $t^{*}$ & AM \\",
        r"\midrule",
    ]
    bolds = [bold_head(row, set_key) for row in rows]
    for hi, h in enumerate(heads):
        if hi:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textbf{{{HEAD_NAME[h]}}}}} \\")
        for row, bold in zip(rows, bolds, strict=True):
            r = row.results[h]
            if row.is_ceiling:
                lines.append(r"\addlinespace[1pt]")
            cells = [r"\quad " + row.label, row.extra]
            if r is None:
                cells.append(rf"\multicolumn{{8}}{{c}}{{{PENDING}}}")
            else:
                cells.append(f_auc_ci(r.auc(set_key), bold=(bold == h), stacked=False))
                cells.append(f_auc(r.auc(set_key, "auprc")[0]))
                cells += _rate_cells(r, set_key, ("det", "com"))
                cells += [f_pct(r.share(op)) for op, _ in OPS]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def comp_text(run: Run, set_key: str) -> str:
    c = run.composition(set_key)
    src = run.src
    n_bg = req(c, "by_label", "background", "n_units", src=src)
    n_co = req(c, "by_label", "cocoa", "n_units", src=src)
    parts = []
    if n_co:
        parts.append(f"{f_int(n_co)} cocoa")
    if n_bg:
        parts.append(f"{f_int(n_bg)} non-cocoa")
    return (
        f"{' and '.join(parts)} test sites, {f_int(req(c, 'n_pixels', src=src))} pixels, "
        f"{f_int(req(c, 'n_cells', src=src))} held-out blocks"
    )


def common_caption(run: Run, d: Design) -> str:
    """Column definitions are given once, in the caption of tab:rq1-windows."""
    del run, d
    return (
        "Columns, the area-matched threshold and the bold rule as in "
        "Table~\\ref{tab:rq1-windows}. AUPRC: pixel AUPRC. "
    )


def bold_note() -> str:
    """The bold rule is stated once, in the caption of tab:rq1-windows."""
    return ""


def aoi_sample_size(run: Run) -> int:
    shares = run.get("reference_shares")
    ns = {req(v, "n_sample", src=run.src) for v in shares.values()}
    if len(ns) != 1:
        raise ResultError(f"{run.src}: reference_shares n_sample differs between heads: {ns}")
    return int(ns.pop())


# ---------------------------------------------------------------------------- figures


def _fig_panels(
    rows: list[Row],
    xlabels: list[str],
    out: Path,
    *,
    shade: tuple[float, float] | None = None,
    xlabel: str,
) -> None:
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")
    heads = [h for h in HEADS if any(h in row.results for row in rows)]
    x = list(range(len(rows)))
    panels = [
        ("Pixel AUROC", lambda r: r.auc("field_sets")),
        (r"Detection rate at $t^*$", lambda r: r.rate("field_sets", "own_t_star", "recall")),
    ]
    for ax, (title, getter) in zip(axes, panels, strict=True):
        if shade is not None:
            ax.axvspan(*shade, color="#eeeeee", lw=0)
        for k, h in enumerate(heads):
            color, marker = STYLE[h]
            dodge = (k - (len(heads) - 1) / 2) * 0.08
            pts: list[tuple[float, float, float, float, bool]] = []
            for xi, row in zip(x, rows, strict=True):
                r = row.results[h]
                if r is None:
                    continue
                p, a, b = getter(r)
                if not a <= p <= b:
                    print(
                        f"WARNING: {r.src}: {title} point {p:.4f} outside its interval "
                        f"[{a:.4f}, {b:.4f}]; error bar clipped at the point",
                        file=sys.stderr,
                    )
                pts.append((xi + dodge, p, max(p - a, 0.0), max(b - p, 0.0), row.is_ceiling))
            for ceil in (False, True):
                sel = [q for q in pts if q[4] == ceil]
                if not sel:
                    continue
                ax.errorbar(
                    [q[0] for q in sel],
                    [q[1] for q in sel],
                    yerr=[[q[2] for q in sel], [q[3] for q in sel]],
                    color=color,
                    marker=marker,
                    mfc="white" if ceil else color,
                    ms=4,
                    lw=0 if ceil else 1.5,
                    elinewidth=1.2,
                    capsize=2,
                    label=None if ceil else HEAD_NAME[h],
                )
        ax.set_xticks(x, xlabels, fontsize=7)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1, decimals=0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def figure_windows(rows: list[Row], out: Path) -> None:
    labels = []
    for row in rows:
        lab = row.label.replace("--", "\u2013").replace(" (ceiling)", "")
        labels.append(f"{lab}\nceiling" if row.is_ceiling else f"{lab}\n{row.extra}")
    if rows and rows[-1].is_ceiling and all(r is None for r in rows[-1].results.values()):
        rows, labels = rows[:-1], labels[:-1]
    _fig_panels(rows, labels, out, xlabel="window (unseen years)")


def figure_years(rows: list[Row], train: list[int], out: Path) -> None:
    labels = [row.label for row in rows]
    idx = [i for i, row in enumerate(rows) if int(row.label) in train]
    _fig_panels(
        rows,
        labels,
        out,
        shade=(min(idx) - 0.5, max(idx) + 0.5),
        xlabel="year (shaded: training years)",
    )


# ---------------------------------------------------------------------------- macros


@dataclass
class Macros:
    groups: list[tuple[str, list[tuple[str, str]]]] = field(default_factory=list)
    names: set[str] = field(default_factory=set)
    prefix: str = "rqOne"

    def group(self, comment: str, prefix: str = "rqOne") -> None:
        self.groups.append((comment, []))
        self.prefix = prefix

    def add(self, name: str, value: str) -> None:
        full = self.prefix + name
        if not re.fullmatch(r"[A-Za-z]+", full):
            raise ValueError(f"bad macro name {full!r}")
        if full in self.names:
            raise ValueError(f"duplicate macro {full}")
        self.names.add(full)
        self.groups[-1][1].append((full, value))

    def add_ci(self, name: str, v: tuple[float, float, float] | None, fmt: Callable) -> None:
        if v is None:
            for suffix in ("", "Lo", "Hi"):
                self.add(name + suffix, PENDING)
            if fmt is f_signed_pp:
                self.add_ci(name + "OneDec", None, f_signed_pp1)
            return
        self.add(name, fmt(v[0]))
        self.add(name + "Lo", fmt(v[1]))
        self.add(name + "Hi", fmt(v[2]))
        if fmt is f_signed_pp:  # whole points can hide the interval sign: one-decimal twin
            self.add_ci(name + "OneDec", v, f_signed_pp1)

    def render(self, header: str, keep: set[str] | None = None) -> str:
        """All macros, or (keep) only those the paper uses; groups left empty are dropped."""
        lines = [
            header,
            "% Macro names: see the module docstring of scripts/rq1_paper_tables.py.",
            r"\providecommand{\rqOnePending}{\textit{pending}}",
            "",
        ]
        for comment, items in self.groups:
            kept = [(n, v) for n, v in items if keep is None or n in keep]
            if not kept:
                continue
            lines.append(f"% {comment}")
            lines += [rf"\newcommand{{\{n}}}{{{v}}}" for n, v in kept]
            lines.append("")
        return "\n".join(lines)


# Result macros are the names that start like this (see the module docstring).
RESULT_MACRO = re.compile(r"(?:rq[A-Z]|tesseraCov|studyArea|tileArea)[A-Za-z]*")
RESULTS_ALL_NOTE = (
    "% Full catalogue of the result macros; the paper inputs results.tex, which holds only\n"
    "% the macros main.tex and the tables use (TeX string pool, see used_macros)."
)


def used_macros(paper: Path, defined: set[str]) -> set[str] | None:
    """Result macros used by main.tex and the generated tables (tables/*.tex), or None when the paper has no main.tex. Every macro name sits in the TeX string pool
    (pdfTeX pool_size, about 5.5 million characters for a document); the full set of result
    macros (results_all.tex) is larger than that, so results.tex holds only these. Stops when
    the text uses a result macro that this run does not define."""
    main = paper / "main.tex"
    if not main.is_file():
        return None
    files = [main, *sorted((paper / "tables").glob("*.tex"))]
    names: set[str] = set()
    for f in files:
        raw = f.read_text(encoding="utf-8").replace(r"\%", "")
        text = "\n".join(ln.split("%", 1)[0] for ln in raw.splitlines())  # drop comments
        names |= set(re.findall(r"\\([A-Za-z]+)", text))
    used = {n for n in names if RESULT_MACRO.fullmatch(n)} - {"rqOnePending"}
    missing = sorted(used - defined)
    if missing:
        raise ResultError(
            f"{len(missing)} result macro(s) used in {rel(paper)} but not defined by this run: "
            + ", ".join(missing[:20])
            + (" ..." if len(missing) > 20 else "")
        )
    return used


def model_macros(
    m: Macros,
    r: Res | None,
    head: str,
    inp: str,
    prefix: str = "",
    probe: bool = False,
    token: str | None = None,
) -> None:
    """Metric macros of one model and input (None = pending). token overrides the head
    token of the names (pending_model_macros)."""
    ht = token or HEAD_TOKEN[head]
    sets = ("field_sets",) if probe else ("field_sets", "ghana", "coldci")
    for s in sets:
        st = SET_TOKEN[s]
        m.add_ci(f"{prefix}Auroc{ht}{st}{inp}", r.auc(s) if r else None, f_auc)
        if probe:
            m.add_ci(
                f"{prefix}Det{ht}{st}{inp}Ts",
                r.rate(s, "own_t_star", "recall") if r else None,
                f_pct_tex,
            )
            continue
        m.add_ci(f"{prefix}Auprc{ht}{st}{inp}", r.auc(s, "auprc") if r else None, f_auc)
        for op, ot in OPS:
            for metric, tok in (("recall", "Det"), ("fpr", "Com")):
                m.add_ci(
                    f"{prefix}{tok}{ht}{st}{inp}{ot}",
                    r.rate(s, op, metric) if r else None,
                    f_pct_tex,
                )
            if s == "field_sets" and r is not None:
                for cls, v in r.classes(s, op).items():
                    if cls != "cocoa":
                        m.add_ci(f"{prefix}Com{class_tok(cls)}{ht}{st}{inp}{ot}", v, f_pct_tex)
        if r is not None and r.get("delta_reference") != r.get("input", "key"):
            m.add_ci(
                f"{prefix}DeltaAuroc{ht}{st}{inp}",
                r.delta(s, "threshold_free", "pixel", "auroc"),
                f_signed_auc,
            )
            for op, ot in OPS:
                lvl = r.level(s)
                for metric, tok in (("recall", "DeltaDet"), ("fpr", "DeltaCom")):
                    m.add_ci(
                        f"{prefix}{tok}{ht}{st}{inp}{ot}",
                        r.delta(s, "operating_points", op, lvl, metric),
                        f_signed_pp,
                    )
    if probe:
        return
    s, st = "map_derived", SET_TOKEN["map_derived"]
    for op, ot in OPS:
        m.add_ci(f"{prefix}Com{ht}{st}{inp}{ot}", r.rate(s, op, "fpr") if r else None, f_pct_tex)
        if r is not None:
            for cls, v in r.classes(s, op).items():
                m.add_ci(f"{prefix}Com{class_tok(cls)}{ht}{st}{inp}{ot}", v, f_pct_tex)
    s, st = "cssvd", SET_TOKEN["cssvd"]
    for op, ot in OPS:
        m.add_ci(
            f"{prefix}Det{ht}{st}{inp}{ot}",
            r.wilson(s, op, "recall") if r else None,
            f_pct_tex,
        )
    for op, ot in OPS:
        m.add(f"{prefix}Share{ht}{inp}{ot}", PENDING if r is None else f_pct_tex(r.share(op)))
    m.add(
        f"{prefix}ThrMa{ht}{inp}",
        PENDING if r is None else f"{r.threshold('matched_area'):.2f}",
    )


def pending_model_macros(
    m: Macros, like: Res | None, head: str, inp: str, prefix: str = "", probe: bool = False
) -> None:
    """The names model_macros writes for `like` (another head's result of the same input:
    same delta and per-class names), with the token of `head`, all \\rqOnePending. For a
    head the run lacks (OPTIONAL_HEADS), so the paper's macros stay defined."""
    if like is None:
        model_macros(m, None, head, inp, prefix=prefix, probe=probe)
        return
    tmp = Macros()
    tmp.group("", prefix=m.prefix)
    model_macros(tmp, like, head, inp, prefix=prefix, probe=probe, token=HEAD_TOKEN[head])
    for name, _ in tmp.groups[0][1]:
        m.add(name.removeprefix(m.prefix), PENDING)


def head_macros(
    m: Macros,
    run: Run | None,
    d: Design,
    mode: str,
    train: list[int],
    inp_key: str,
    tok: str,
    prefix: str = "",
    probe: bool = False,
) -> None:
    """model_macros for every head of HEADS on one input: the run's result, or pending
    names (pending_model_macros) for a head the run lacks; run None writes pending."""
    have = run_heads(run)
    present = [h for h in HEADS if h in have]
    for h in HEADS:
        if run is None:
            model_macros(m, None, h, tok, prefix=prefix, probe=probe)
        elif h in have:
            model_macros(m, run.result(mode, h, train, inp_key), h, tok, prefix, probe)
        else:
            if h not in OPTIONAL_HEADS:
                raise ResultError(f"{run.src}: no {h} models")
            like = run.result(mode, present[0], train, inp_key) if present else None
            pending_model_macros(m, like, h, tok, prefix=prefix, probe=probe)


def head_diff_macros(m: Macros, run: Run, group: str, inputs: dict[str, str]) -> None:
    """Paired AUROC differences between every pair of HEADS; pairs with a head the run
    lacks (OPTIONAL_HEADS) are written as pending."""
    hc = run.head_comparison()
    src = rel(run.root / "head_comparison.json")
    have = run_heads(run)
    for s in ("field_sets", "ghana"):
        for key, tok in inputs.items():
            blk = req(hc, "groups", group, "sets", s, "inputs", key, src=src)
            for ia, a in enumerate(HEADS):
                for b in HEADS[:ia]:
                    name = f"AurocDiff{HEAD_TOKEN[a]}Minus{HEAD_TOKEN[b]}{SET_TOKEN[s]}{tok}"
                    if a not in have or b not in have:
                        m.add_ci(name, None, f_signed_auc)
                        continue
                    d = req(
                        blk,
                        f"{a}_minus_{b}",
                        "delta",
                        "threshold_free",
                        "pixel",
                        "auroc",
                        src=src,
                    )
                    lo, hi = req(d, "ci95", src=src)
                    v = (req(d, "point", src=src), _num(lo, src), _num(hi, src))
                    m.add_ci(name, v, f_signed_auc)


def composition_macros(m: Macros, run: Run, prefix: str = "") -> None:
    for s in ("field_sets", "ghana", "cssvd", "coldci", "map_derived"):
        c = run.composition(s)
        st = class_tok(s)
        g = lambda *p, c=c: req(c, *p, src=run.src)  # noqa: E731
        m.add(f"{prefix}NUnits{st}", f_int(g("n_units")))
        m.add(f"{prefix}NPixels{st}", f_int(g("n_pixels")))
        m.add(f"{prefix}NCells{st}", f_int(g("n_cells")))
        for lab in ("cocoa", "background"):
            m.add(f"{prefix}NUnits{class_tok(lab)}{st}", f_int(g("by_label", lab, "n_units")))
            m.add(f"{prefix}NPixels{class_tok(lab)}{st}", f_int(g("by_label", lab, "n_pixels")))
        for cls in g("by_class"):
            if cls in ("cocoa", "background"):
                continue
            m.add(f"{prefix}NUnitsClass{class_tok(cls)}{st}", f_int(g("by_class", cls, "n_units")))
        for source, per in g("n_pixels_per_unit").items():
            m.add(
                f"{prefix}NPixPerUnitMedian{class_tok(source)}{st}",
                f"{req(per, 'median', src=run.src):g}",
            )


def kalischek_macros(m: Macros, results: Path, band_dir: Path | None = None) -> list[str]:
    """Kalischek share check (results/kalischek_share_check.json) and band tables
    (band_dir, default results/kalischek_band)."""
    srcs = []
    p = results / "kalischek_share_check.json"
    k = load_json(p)
    src = rel(p)
    srcs.append(src)
    m.group(f"Kalischek map share and overlap on the AOI sample ({src})")
    m.add("KalNSample", f_int(req(k, "n_sample", src=src)))
    m.add("KalNValid", f_int(req(k, "kalischek_valid", src=src)))
    for t, v in req(k, "kalischek_share", src=src).items():
        m.add(f"KalShare{t_tok(float(t))}", f_pct_tex(v))
    for key, o in req(k, "ours", src=src).items():
        head, w = key.split("_", 1)
        a, b = (int(x) for x in w.removeprefix("window_").split("-"))
        tok = HEAD_TOKEN[head] + window_tok(a, b)
        m.add(f"KalOursTStar{tok}", f"{req(o, 't_star', src=src):.3f}")
        for t, v in req(o, "share", src=src).items():
            m.add(f"KalOursShare{tok}{'Ts' if t == 't_star' else t_tok(float(t))}", f_pct_tex(v))
        for stratum, v in req(o, "mean_p_by_kalischek_stratum", src=src).items():
            if stratum.startswith("n_"):
                m.add(f"KalStratumN{class_tok(stratum[2:])}{tok}", f_int(v))
            else:
                m.add(f"KalMeanP{class_tok(stratum)}{tok}", f"{v:.2f}")
        for t, vs in req(o, "vs_kalischek_065", src=src).items():
            ttok = "Ts" if t == "t_star" else t_tok(float(t))
            for name, v in vs.items():
                m.add(f"KalVs{class_tok(name)}{tok}{ttok}", f_pct_tex(v))

    band = band_dir if band_dir is not None else results / "kalischek_band"
    p = band / "strata.json"
    s = load_json(p)
    src = rel(p)
    srcs.append(src)
    m.group(f"Kalischek band strata: land cover and loss history per agreement stratum ({src})")
    loss_tok = LOSS_TOK

    def stratum_macros(case: str, st: dict) -> None:
        g = lambda *q: req(st, *q, src=src)  # noqa: E731
        m.add(f"BandN{case}", f_int(g("n")))
        m.add(f"BandShare{case}", f_pct_tex(g("share")))
        for lc, v in g("worldcover").items():
            m.add(f"BandWorldcover{class_tok(lc)}{case}", f_pct_tex(v))
        m.add(f"BandTreecoverMean{case}", f"{g('treecover2000_mean'):.0f}" + r"\%")
        for b, v in g("treecover2000").items():
            lo, hi = (int(x) for x in b.split("-"))
            m.add(
                f"BandTreecover{words(lo)}{'Hundred' if hi == 100 else words(hi)}{case}",
                f_pct_tex(v),
            )
        for b, v in g("lossyear").items():
            if b not in loss_tok:
                raise ResultError(f"{src}: unknown loss bin {b!r}")
            m.add(f"BandLoss{loss_tok[b]}{case}", f_pct_tex(v))
        for c, v in g("country").items():
            m.add(f"BandCountry{class_tok(c)}{case}", f_pct_tex(v))
        for b, v in g("kalischek_p_hist").items():
            if b not in KAL_BIN_TOK:
                raise ResultError(f"{src}: unknown Kalischek P bin {b!r}")
            m.add(f"BandKalBin{KAL_BIN_TOK[b]}{case}", f_pct_tex(v))

    stratum_macros("AllValid", req(s, "all_valid_pixels", src=src))
    for key, blk in s.items():
        if key in ("meta", "all_valid_pixels"):
            continue
        mm = re.fullmatch(r"(\w+) window_(\d{4})-(\d{4}) at (own t\*|[\d.]+)", key)
        if not mm:
            raise ResultError(f"{src}: unexpected stratum block {key!r}")
        head, a, b, t = mm.groups()
        case = HEAD_TOKEN[head] + window_tok(int(a), int(b))
        case += "Ts" if t == "own t*" else t_tok(float(t))
        meta = req(blk, "meta", src=src)
        for name in (
            "our_share",
            "kalischek_cocoa_called",
            "kalischek_noncocoa_called",
            "band_002_065_share",
            "band_called",
            "le002_called",
        ):
            tok = class_tok(name.replace("002_065", "mid").replace("le002", "low"))
            m.add(f"BandMeta{tok}{case}", f_pct_tex(req(meta, name, src=src)))
        for sname, st in req(blk, "strata", src=src).items():
            stratum_macros(class_tok(sname) + case, st)

    p = band / "field_sets.json"
    f = load_json(p)
    src = rel(p)
    srcs.append(src)
    m.group(f"Kalischek band: field-set rates per head and threshold, unit mean rule ({src})")
    for w, heads in f.items():
        a, b = (int(x) for x in w.removeprefix("window_").split("-"))
        for head, ops in heads.items():
            tok = HEAD_TOKEN[head] + window_tok(a, b)
            for opk, vals in ops.items():
                if opk == "counts":
                    for name, n in vals.items():
                        m.add(f"BandFieldCount{class_tok(name)}{tok}", f_int(n))
                    continue
                ot = "Ts" if opk == "t*" else t_tok(float(opk))
                for name, v in vals.items():
                    if name == "t":
                        continue
                    m.add(f"BandField{class_tok(name)}{tok}{ot}", f_pct_tex(v))

    p = band / "threshold_curve.json"
    c = load_json(p)
    src = rel(p)
    srcs.append(src)
    m.group(f"Kalischek band: xgb threshold sweep on the AOI sample and field sets ({src})")
    for w, pts in c.items():
        a, b = (int(x) for x in w.removeprefix("window_").split("-"))
        for pt in pts:
            tok = window_tok(a, b) + "At" + t_tok(req(pt, "t", src=src))
            for name, v in pt.items():
                if name != "t":
                    m.add(f"Curve{class_tok(name)}{tok}", f_pct_tex(v))
    return srcs


def _pt_ci(d: dict, src: str, *path: str) -> tuple[float, float, float]:
    v = req(d, *path, src=src)
    lo, hi = req(v, "ci95", src=src)
    return req(v, "point", src=src), _num(lo, src), _num(hi, src)


def _f_pct1_tex(x: float) -> str:
    return f"{100.0 * x:.1f}" + r"\%"


E4_SETS = {"field_sets": "", "ghana": "Ghana", "cssvd": "Cssvd", "coldci": "Coldci"}
E4_OPS = {"kalischek_065": "SixtyFive", "matched_area": "Ma", "own_t_star": "Ts"}


def e4_macros(m: Macros, path: Path, train: list[int]) -> str:
    """E4: the Kalischek map on the B1 held-out units (scripts/e4_kalischek_units.py)."""
    e = load_json(path)
    src = rel(path)
    g = lambda *q: req(e, *q, src=src)  # noqa: E731

    def prod_tok(product: str) -> str:
        if product == "kalischek":
            return ""
        mm = re.fullmatch(r"ours_(\d{4})-(\d{4})", product)
        if not mm:
            raise ResultError(f"{src}: unknown product {product!r}")
        return "Ours" + window_tok(int(mm.group(1)), int(mm.group(2)))

    m.group(f"E4 Kalischek map: thresholds and AOI shares ({src})", prefix="rqTwoKal")
    ma = g("matched_area")
    mg = lambda *q: req(ma, *q, src=src)  # noqa: E731
    m.add("NSample", f_int(mg("n_sample")))
    m.add("NValid", f_int(mg("n_sample_kalischek_valid")))
    m.add("ShareSixtyFive", f_pct_tex(mg("kalischek_share_at_065")))
    m.add("ShareSixtyFiveOneDec", _f_pct1_tex(mg("kalischek_share_at_065")))
    m.add("ShareMa", f_pct_tex(mg("kalischek_achieved_share")))
    m.add("ShareMaOneDec", _f_pct1_tex(mg("kalischek_achieved_share")))
    m.add("RefShare", f_pct_tex(mg("reference_share")))
    m.add("RefShareOneDec", _f_pct1_tex(mg("reference_share")))
    m.add(
        "OursShareMaOnKalValidOneDec",
        _f_pct1_tex(mg("ours_share_at_matched_threshold_on_kalischek_valid_pixels")),
    )
    if g("operating_points", "kalischek", "matched_area") != mg("kalischek_threshold"):
        raise ResultError(f"{src}: Kalischek matched threshold differs between blocks")
    m.add("Head", HEAD_NAME[g("head")])
    for product, ops in g("operating_points").items():
        for op, t in ops.items():
            if t is None:
                raise ResultError(f"{src}: operating_points/{product}/{op} is null")
            m.add(
                f"Thr{prod_tok(product)}{E4_OPS[op]}",
                f"{t:.3f}" if op == "own_t_star" else f"{t:.2f}",
            )

    m.group(
        f"E4 per set and product: detection, commission, pixel AUROC ({src})", prefix="rqTwoKal"
    )
    for s, st in E4_SETS.items():
        blk = g("sets", s)
        n_bg = req(blk, "composition_full", "by_label", "background", "n_units", src=src)
        mu = req(blk, "matched_units", src=src)
        tok = st or "FieldSets"
        m.add(
            f"NUnits{tok}", f_int(req(mu, "n_units", src=src) - req(mu, "n_units_dropped", src=src))
        )
        m.add(f"NUnitsDropped{tok}", f_int(req(mu, "n_units_dropped", src=src)))
        m.add(f"NUnitsPartial{tok}", f_int(req(mu, "n_units_partial", src=src)))
        m.add(f"NPixelsNodata{tok}", f_int(req(mu, "n_pixels_nodata", src=src)))
        # cells holding units with Kalischek data (the summary's count); the bootstrap draws
        # stay those of B1 (draws_fingerprint_equals_B1), over NCellsBoot cells
        m.add(f"NCells{tok}", f_int(req(blk, "composition", "n_cells", src=src)))
        m.add(f"NCellsBoot{tok}", f_int(req(blk, "bootstrap", "n_cells", src=src)))
        for product, ops in req(blk, "headline", src=src).items():
            pt = prod_tok(product)
            if n_bg:
                auc = req(blk, "pixel_auroc", product, "point", "auroc", src=src)
                m.add_ci(f"Auroc{pt}{st}", (auc, *_pt_auc_ci(blk, src, product)), f_auc)
            for op, row in ops.items():
                ot = E4_OPS[op]
                m.add_ci(f"Det{pt}{st}{ot}", _pt_ci(row, src, "detection"), f_pct_tex)
                if n_bg:
                    m.add_ci(f"Com{pt}{st}{ot}", _pt_ci(row, src, "commission"), f_pct_tex)
                else:
                    lo, hi = req(row, "wilson95", "ci95", "recall", src=src)
                    m.add(f"Det{pt}{st}{ot}WilsonLo", f_pct_tex(_num(lo, src)))
                    m.add(f"Det{pt}{st}{ot}WilsonHi", f_pct_tex(_num(hi, src)))
                if s == "ghana":
                    for cls in req(row, "per_class_called_cocoa", src=src):
                        if cls != "cocoa":
                            v = _pt_ci(row, src, "per_class_called_cocoa", cls)
                            m.add_ci(f"Com{class_tok(cls)}{pt}{st}{ot}", v, f_pct_tex)

    m.group(
        f"E4 paired differences, ours minus Kalischek, and wording-rule verdicts ({src})",
        prefix="rqTwoKal",
    )
    for key, c in g("comparisons").items():
        mm = re.fullmatch(r"w(\d{4})-(\d{4})_(matched|tstar)_vs_kal_(matched|065)", key)
        if not mm:
            raise ResultError(f"{src}: unexpected comparison {key!r}")
        a, b = int(mm.group(1)), int(mm.group(2))
        ct = "" if [a, b] == [train[0], train[-1]] else window_tok(a, b)
        ct += "Ma" if mm.group(3) == "matched" else "Ts"
        m.add_ci(f"DeltaDet{ct}", _pt_ci(c, src, "detection_field_set_cocoa_units"), f_signed_pp)
        m.add_ci(
            f"DeltaCom{ct}", _pt_ci(c, src, "commission_ghana_other_land_use_units"), f_signed_pp
        )
        m.add(f"Verdict{ct}", verdict_label(req(c, "verdict", src=src)))
        for s, st in E4_SETS.items():
            bs = req(c, "by_set", s, src=src)
            tok = st or "FieldSets"
            m.add_ci(f"DeltaDet{tok}{ct}", _pt_ci(bs, src, "detection"), f_signed_pp)
            if s == "cssvd":
                continue
            m.add_ci(f"DeltaCom{tok}{ct}", _pt_ci(bs, src, "commission"), f_signed_pp)
            m.add_ci(f"DeltaAuroc{tok}{ct}", _pt_ci(bs, src, "pixel_auroc"), f_signed_auc)
    return src


def _pt_auc_ci(blk: dict, src: str, product: str) -> tuple[float, float]:
    lo, hi = req(blk, "pixel_auroc", product, "ci95", "auroc", src=src)
    return _num(lo, src), _num(hi, src)


TRAJ_CONTROLS = {
    "mature cocoa (both, no loss)": "MatureCocoa",
    "forest (neither, WorldCover tree, no loss)": "Forest",
    "ours_only, no loss": "OursOnlyNoLoss",
    "ours_only, loss 2019-2021": "OursOnlyLossNineteenTwentyOne",
}


def f_signed3(x: float) -> str:
    return rf"\ensuremath{{{x:+.3f}}}"


def trajectory_macros(m: Macros, path: Path) -> str:
    """Young-farm trajectory check: pooled single-year xgb probabilities per AOI stratum."""
    t = load_json(path)
    src = rel(path)
    g = lambda *q: req(t, *q, src=src)  # noqa: E731
    years = [str(y) for y in range(2019, 2026)]

    m.group(f"Trajectory check: sample, thresholds, stratum sizes ({src})")
    m.add("TrajNSample", f_int(g("meta", "n_sample")))
    m.add("TrajNValid", f_int(g("meta", "n_valid")))
    m.add("TrajTStarPooled", f"{g('meta', 'pooled_t_star'):.3f}")
    m.add("TrajTStarWindow", f"{g('meta', 'window_t_star'):.3f}")
    for stratum, v in g("meta", "strata_share").items():
        m.add(f"TrajShare{class_tok(stratum)}", f_pct_tex(v))
    per_year = g("a_pooled_per_year")
    for stratum, bins in per_year.items():
        for b, v in bins.items():
            lt = "All" if b == "all" else LOSS_TOK[b]
            m.add(f"TrajN{class_tok(stratum)}{lt}", f_int(req(v, "n", src=src)))

    m.group(
        f"Trajectory check: mean pooled probability per stratum and year; AOI-wide = n-weighted mean of the four strata ({src})"
    )
    n_tot = 0
    acc = dict.fromkeys(years, 0.0)
    for stratum in per_year:
        row = req(per_year, stratum, "all", src=src)
        n = req(row, "n", src=src)
        n_tot += n
        for y in years:
            v = req(row, "mean", y, src=src)
            acc[y] += n * v
            m.add(f"TrajMean{class_tok(stratum)}{year_tok(int(y))}", f"{v:.3f}")
    if n_tot != g("meta", "n_valid"):
        raise ResultError(f"{src}: strata n {n_tot} != meta/n_valid")
    for y in years:
        m.add(f"TrajMeanAoi{year_tok(int(y))}", f"{acc[y] / n_tot:.3f}")

    m.group(f"Trajectory check: controls, mean per year, change and noise ({src})")
    for key, ct in TRAJ_CONTROLS.items():
        c = g("c_controls", key)
        cg = lambda *q, c=c: req(c, *q, src=src)  # noqa: E731
        m.add(f"TrajN{ct}", f_int(cg("n")))
        for y in years:
            m.add(f"TrajMean{ct}{year_tok(int(y))}", f"{cg('mean', y):.3f}")
        m.add(f"TrajDTwentyFiveNineteen{ct}", f_signed3(cg("d_2025_2019")))
        m.add(f"TrajDTwentyFiveTwentyOne{ct}", f_signed3(cg("d_2025_2021")))
        m.add(f"TrajRise{ct}", f_pct_tex(cg("rise_gt_0.2_2021_2025")))
        m.add(f"TrajFall{ct}", f_pct_tex(cg("fall_gt_0.2_2021_2025")))
        m.add(f"TrajSd{ct}", f"{cg('sd_over_years'):.3f}")
        m.add(f"TrajStep{ct}", f"{cg('mean_abs_step'):.3f}")
    if set(g("c_controls")) != set(TRAJ_CONTROLS):
        raise ResultError(f"{src}: c_controls keys {sorted(g('c_controls'))} changed")

    m.group(f"Trajectory check: shape per stratum and Hansen loss bin, ours_only and both ({src})")
    for stratum in ("ours_only", "both"):
        for b, v in g("b_shape", stratum).items():
            tok = class_tok(stratum) + ("All" if b == "all" else LOSS_TOK[b])
            vg = lambda *q, v=v: req(v, *q, src=src)  # noqa: E731
            m.add(f"TrajDTwentyFiveNineteen{tok}", f_signed3(vg("d_2025_2019")))
            m.add(f"TrajDTwentyFiveTwentyOne{tok}", f_signed3(vg("d_2025_2021")))
            m.add(f"TrajRise{tok}", f_pct_tex(vg("rise_gt_0.2_2021_2025")))
            m.add(f"TrajFall{tok}", f_pct_tex(vg("fall_gt_0.2_2021_2025")))

    m.group(
        f"Trajectory check: single Hansen loss year, mean per year and the step into the loss year ({src})"
    )
    for stratum in ("ours_only", "both"):
        for ly, v in g("b_single_loss_year", stratum).items():
            tok = f"{class_tok(stratum)}Loss{year_tok(int(ly))}"
            m.add(f"TrajN{tok}", f_int(req(v, "n", src=src)))
            for y in years:
                m.add(f"TrajMean{tok}In{year_tok(int(y))}", f"{req(v, 'mean', y, src=src):.3f}")
            if int(ly) > int(years[0]):
                step = req(v, "mean", ly, src=src) - req(v, "mean", str(int(ly) - 1), src=src)
                m.add(f"TrajStep{tok}", f_signed3(step))
    return src


def ceiling_diff_macros(m: Macros, run: Run, ceiling: Run | None, d: Design) -> None:
    """Ceiling minus the training-window classifier on the ceiling window, per head.

    rq1_eval keeps paired replicate arrays only within one run (head_comparison.json,
    delta_vs_reference); across the B1 and T4 runs no paired draws are stored, so the
    difference is a point value (names end in PointOnly). Pending until T4 exists.
    """
    m.group(
        "Ceiling minus the "
        f"{d.train[0]}-{d.train[-1]} classifier on window {d.ceiling[0]}-{d.ceiling[-1]}, "
        "point difference only: no paired draws across the B1 and T4 runs "
        f"({rel(ceiling.root) if ceiling else 'ceiling run pending'}, {rel(run.root)})"
    )
    train = win_years(d.train)
    cw = win_years(d.ceiling)
    key = win_key(d.ceiling)
    for h in HEADS:
        ht = HEAD_TOKEN[h]
        has_b = h in run_heads(run)
        c = ceiling.result("concat", h, cw, key) if has_b and h in run_heads(ceiling) else None
        b = run.result("concat", h, train, key) if has_b else None
        for s in ("field_sets", "ghana", "coldci"):
            st = SET_TOKEN[s]
            name = f"CeilDiffAuroc{ht}{st}PointOnly"
            if c is None or b is None:
                m.add(name, PENDING)
            else:
                m.add(name, f_signed_auc(c.auc(s)[0] - b.auc(s)[0]))
            for op, ot in OPS:
                for metric, tok in (("recall", "Det"), ("fpr", "Com")):
                    name = f"CeilDiff{tok}{ht}{st}{ot}PointOnly"
                    if c is None or b is None:
                        m.add(name, PENDING)
                        m.add(name + "OneDec", PENDING)
                        continue
                    dv = c.rate(s, op, metric)[0] - b.rate(s, op, metric)[0]
                    m.add(name, f_signed_pp(dv))
                    m.add(name + "OneDec", f_signed_pp1(dv))


def labels_rule_macros(m: Macros, run: Run) -> str:
    """Label counts, held-out split and B1 rule counts from the sweep's run_config.json."""
    path = REPO / run.get("data_paths", "run_config")
    rc = load_json(path)
    src = rel(path)
    bi = req(rc, "build_info", src=src)
    m.group(f"Label sets and held-out split per dataset ({src} build_info.holdout_params)")
    per = req(bi, "holdout_params", "diagnostics", "per_dataset", src=src)
    if set(per) != set(LABEL_TOK):
        raise ResultError(f"{src}: per_dataset keys {sorted(per)} != {sorted(LABEL_TOK)}")
    for ds, tok in LABEL_TOK.items():
        v = req(per, ds, src=src)
        m.add(f"Labels{tok}N", f_int(req(v, "n_points", src=src)))
        m.add(f"Labels{tok}NHoldout", f_int(req(v, "n_holdout", src=src)))
        m.add(
            f"Labels{tok}HoldoutShareOneDec",
            _f_pct1_tex(req(v, "achieved_holdout_frac", src=src)),
        )
    m.group(f"B1 rules: cross-source buffer, small patches, exclusion extras ({src} build_info)")
    cb = req(bi, "cross_source_buffer", src=src)
    m.add("RuleBufferM", f"{req(cb, 'buffer_m', src=src):.0f}")
    tot_u = tot_p = 0
    for source, v in req(cb, "per_source", src=src).items():
        tok = class_tok(source)
        for key, name in (
            ("units_dropped", "UnitsDropped"),
            ("units_before", "UnitsBefore"),
            ("px_dropped", "PxDropped"),
            ("px_before", "PxBefore"),
        ):
            m.add(f"RuleBuffer{name}{tok}", f_int(req(v, key, src=src)))
        tot_u += req(v, "units_dropped", src=src)
        tot_p += req(v, "px_dropped", src=src)
    m.add("RuleBufferUnitsDroppedTotal", f_int(tot_u))
    m.add("RuleBufferPxDroppedTotal", f_int(tot_p))
    rcnt = req(bi, "rule_counts", src=src)
    tr = req(rcnt, "coldci_bg_train_small_dropped", src=src)
    ho = req(rcnt, "coldci_bg_holdout_small_dropped", src=src)
    m.add("RuleSmallDroppedTrain", f_int(tr))
    m.add("RuleSmallDroppedHoldout", f_int(ho))
    m.add("RuleSmallDroppedTotal", f_int(tr + ho))
    m.add("RuleSmallMinHa", f"{req(rc, 'coldci_min_background_ha', src=src):g}")
    for k, v in req(bi, "exclusion_extra_positives", src=src).items():
        m.add(f"RuleExcl{class_tok(k)}", f_int(v))
    return src


# ---------------------------------------------------------------------------- T3 and T7

T3_SETS = {"field_sets": "", "ghana": "Ghana", "coldci": "Coldci"}


def _t3_rows(t3: dict, src: str, run: Run, head: str, train: list[int], w: list[int]) -> dict:
    """Before/after block of one head, window and set; before must equal the B1 file."""
    cfg = run.config_key("concat", head, train)
    return req(t3, "results", cfg, win_key(w), src=src)


def _t3_vals(blk: dict, src: str) -> dict[str, tuple[float, float, float]]:
    out = {}
    tf = req(blk, "threshold_free", "pixel", src=src)
    lo, hi = req(tf, "ci95", "auroc", src=src)
    out["auroc"] = (req(tf, "point", "auroc", src=src), _num(lo, src), _num(hi, src))
    lvl = req(blk, "primary_level", src=src)
    for op, ot in OPS:
        row = req(blk, "operating_points", op, lvl, src=src)
        for metric, tok in (("recall", "Det"), ("fpr", "Com")):
            lo, hi = req(row, "ci95", metric, src=src)
            out[f"{tok}{ot}"] = (req(row, "point", metric, src=src), _num(lo, src), _num(hi, src))
    out["n_units"] = req(blk, "composition", "n_units", src=src)
    return out


def t3_check_before(t3: dict, src: str, run: Run, d: Design) -> None:
    """The before rows reproduce rq1_eval (B1); stop if they do not."""
    train = win_years(d.train)
    for h in ("lr", "xgb"):
        for w in d.windows:
            res = run.result("concat", h, train, win_key(w))
            for s in T3_SETS:
                b = _t3_vals(req(_t3_rows(t3, src, run, h, train, w), s, "before", src=src), src)
                if abs(b["auroc"][0] - res.auc(s)[0]) > 1e-12:
                    raise ResultError(f"{src}: before AUROC {h} {w} {s} differs from {res.src}")
                if abs(b["DetTs"][0] - res.rate(s, "own_t_star", "recall")[0]) > 1e-12:
                    raise ResultError(f"{src}: before detection {h} {w} {s} differs from {res.src}")


def young_farm_table(t3: dict, src: str, run: Run, d: Design, heads: list[str], header: str) -> str:
    train = win_years(d.train)
    rule = req(t3, "rule", src=src)
    no_flag = req(rule, "windows_that_cannot_flag", src=src)
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Field-survey set rows with the test sites flagged as young farms removed. "
        r"Flag: at least 10\% of the site's pixels in Hansen GFC loss dated after the window's "
        r"last year, with treecover2000 $\geq 30\%$; flagged test sites of both classes are "
        r"removed. Before: the rows of Table~\ref{tab:rq1-windows}; after: a fresh cluster "
        f"bootstrap on the remaining held-out blocks ({f_int(req(t3, 'seeds', 'n_draws', src=src))} "
        r"draws), so before and after are "
        r"not paired. Hansen v1.12 ends 2024 and flags loss on tree cover only, so "
        + " and ".join(range_tex(*map(int, k.removeprefix("window_").split("-"))) for k in no_flag)
        + r" flag nothing (after equals before). Removed: flagged cocoa/non-cocoa test sites. "
        r"Columns as in Table~\ref{tab:rq1-windows}.}",
        r"\label{tab:rq1-young-farm}",
        r"\begin{tabular}{@{}lllrlrrrr@{}}",
        r"\toprule",
        r" & & & & & \multicolumn{2}{c}{Det.} & \multicolumn{2}{c}{FPR} \\",
        r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Window & Rows & Sites & Removed & AUROC & $t^{*}$ & AM & $t^{*}$ & AM \\",
        r"\midrule",
    ]
    for hi, h in enumerate(heads):
        if hi:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textbf{{{HEAD_NAME[h]}}}}} \\")
        for w in d.windows:
            blk = req(_t3_rows(t3, src, run, h, train, w), "field_sets", src=src)
            rem = req(blk, "removed", src=src)
            for which in ("before", "after"):
                v = _t3_vals(req(blk, which, src=src), src)
                cells = [
                    r"\quad " + range_tex(w[0], w[-1]) if which == "before" else "",
                    which,
                    f_int(v["n_units"]),
                    (
                        f"{f_int(req(rem, 'cocoa_units', src=src))}/"
                        f"{f_int(req(rem, 'background_units', src=src))}"
                        if which == "after"
                        else ""
                    ),
                    f_auc_ci(v["auroc"], stacked=False),
                ]
                cells += [f_pct(v[k][0]) for k in ("DetTs", "DetMa", "ComTs", "ComMa")]
                lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def young_farm_macros(m: Macros, t3: dict, src: str, run: Run, d: Design) -> None:
    train = win_years(d.train)
    m.group(f"T3 young-farm flag: training farms and held-out units flagged ({src})")
    tf = req(t3, "training_flag_share_after_2021", src=src)
    m.add("YfTrainFlagN", f_int(req(tf, "n_flagged", src=src)))
    m.add("YfTrainNFarms", f_int(req(tf, "n_farms", src=src)))
    m.add("YfTrainFlagShare", f_pct_tex(req(tf, "share_flagged", src=src)))
    m.add("YfTrainFlagShareOneDec", _f_pct1_tex(req(tf, "share_flagged", src=src)))
    for w in d.windows:
        wt = window_tok(*w)
        v = req(t3, "training_ghana_farms_flagged", win_key(w), src=src)
        m.add(f"YfTrainFlagN{wt}", f_int(req(v, "n_flagged", src=src)))
        m.add(f"YfTrainFlagShare{wt}OneDec", _f_pct1_tex(req(v, "share_flagged", src=src)))
    for comp, per in req(t3, "flagged_counts", src=src).items():
        for w in d.windows:
            v = req(per, win_key(w), src=src)
            tok = f"{class_tok(comp)}{window_tok(*w)}"
            m.add(f"YfFlaggedN{tok}", f_int(req(v, "n_flagged", src=src)))
            m.add(f"YfFlaggedUnits{tok}", f_int(req(v, "n_units", src=src)))
            m.add(f"YfFlaggedShare{tok}OneDec", _f_pct1_tex(req(v, "share_flagged", src=src)))
    m.group(
        f"T3 before/after rows (after: fresh bootstrap, not paired) and after minus before ({src})"
    )
    for h in ("lr", "xgb"):
        for w in d.windows:
            blks = _t3_rows(t3, src, run, h, train, w)
            for s, st in T3_SETS.items():
                blk = req(blks, s, src=src)
                tok = f"{HEAD_TOKEN[h]}{st}{window_tok(*w)}"
                rem = req(blk, "removed", src=src)
                m.add(f"YfRemoved{tok}", f_int(req(rem, "units", src=src)))
                m.add(f"YfRemovedCocoa{tok}", f_int(req(rem, "cocoa_units", src=src)))
                m.add(f"YfRemovedBackground{tok}", f_int(req(rem, "background_units", src=src)))
                vals = {k: _t3_vals(req(blk, k, src=src), src) for k in ("before", "after")}
                for k, v in vals.items():
                    ba = k.capitalize()
                    m.add(f"YfUnits{tok}{ba}", f_int(v["n_units"]))
                    for metric in ("DetTs", "DetMa", "ComTs", "ComMa"):
                        name = f"Yf{metric[:3]}{tok}{metric[3:]}{ba}"
                        m.add_ci(name, v[metric], f_pct_tex)
                    m.add_ci(f"YfAuroc{tok}{ba}", v["auroc"], f_auc)
                diff = vals["after"]["auroc"][0] - vals["before"]["auroc"][0]
                m.add(f"YfDiffAuroc{tok}", f_signed_auc(diff))
                for metric in ("DetTs", "DetMa", "ComTs", "ComMa"):
                    dv = vals["after"][metric][0] - vals["before"][metric][0]
                    name = f"YfDiff{metric[:3]}{tok}{metric[3:]}"
                    m.add(name, f_signed_pp(dv))
                    m.add(name + "OneDec", f_signed_pp1(dv))


CAL_SETS = {"field_sets": "", "coldci": "Coldci"}


def _cal_inputs(run: Run, d: Design) -> list[tuple[str, str, str, str]]:
    """(mode, input key, macro token, row label) for windows and pooled years."""
    out = [("concat", win_key(w), window_tok(*w), range_tex(w[0], w[-1])) for w in d.windows]
    out += [("pooled", f"pooled_{y}", f"Year{year_tok(y)}", str(y)) for y in d.years]
    return out


def _cal_vals(t7: dict, src: str, cfg: str, inp: str, s: str) -> dict[str, float]:
    blk = req(t7, "models", cfg, "inputs", inp, "sets", s, src=src)
    return {
        "Ece": req(blk, "ece", src=src),
        "MeanPCocoa": req(blk, "mean_prob", "pixel", "cocoa", src=src),
        "MeanPBackground": req(blk, "mean_prob", "pixel", "background", src=src),
        "Brier": req(blk, "brier", src=src),
    }


def calibration_table(
    t7: dict, src: str, run: Run, d: Design, heads: list[str], header: str
) -> str:
    train = win_years(d.train)
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Calibration per window (three-year model) and per year (single-year "
        "model), pixel level on the held-out blocks: expected calibration error (ECE, "
        f"{req(t7, 'bins', 'n_bins', src=src)} equal-width bins), mean predicted cocoa "
        r"probability of cocoa pixels ($\bar{P}_{c}$) and of non-cocoa pixels "
        r"($\bar{P}_{n}$), and Brier score. The values depend on the class mix of each set; "
        r"COLD-CI is circular by construction.}",
        r"\label{tab:rq1-calibration}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Field-survey sets} & \multicolumn{4}{c}{COLD-CI} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Input & ECE & $\bar{P}_{c}$ & $\bar{P}_{n}$ & Brier & ECE & $\bar{P}_{c}$ & "
        r"$\bar{P}_{n}$ & Brier \\",
        r"\midrule",
    ]
    for hi, h in enumerate(heads):
        if hi:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textbf{{{HEAD_NAME[h]}}}}} \\")
        last_mode = None
        for mode, inp, _tok, label in _cal_inputs(run, d):
            if mode != last_mode:
                title = "three-year model" if mode == "concat" else "single-year model"
                lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\quad\textit{{{title}}}}} \\")
                last_mode = mode
            cfg = run.config_key(mode, h, train)
            cells = [r"\qquad " + label]
            for s in CAL_SETS:
                v = _cal_vals(t7, src, cfg, inp, s)
                cells += [f"{v[k]:.3f}" for k in ("Ece", "MeanPCocoa", "MeanPBackground", "Brier")]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def calibration_macros(m: Macros, t7: dict, src: str, run: Run, d: Design) -> None:
    train = win_years(d.train)
    m.group(f"T7 calibration, pixel level: ECE, mean P per class, Brier ({src})")
    m.add("CalNBins", str(req(t7, "bins", "n_bins", src=src)))
    for h in ("lr", "xgb"):
        for mode, inp, tok, _label in _cal_inputs(run, d):
            cfg = run.config_key(mode, h, train)
            for s, st in CAL_SETS.items():
                for metric, v in _cal_vals(t7, src, cfg, inp, s).items():
                    m.add(f"Cal{metric}{HEAD_TOKEN[h]}{st}{tok}", f"{v:.3f}")


# ---------------------------------------------------------------------------- main


def git_info() -> str:
    try:
        h = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return h + ("-dirty" if dirty else "")


# ---------------------------------------------------------------------------- per-tile Kalischek (T1 gate) and cost (C1)

COUNTRY_NAME = {"civ": "C\\^ote d'Ivoire", "gha": "Ghana"}


def f_hours(s: float) -> str:
    """Seconds as hours with one decimal, minutes under one hour."""
    if s < 3600:
        return f"{s / 60:.0f}~min"
    return f"{s / 3600:.1f}~h"


def kalischek_tiles_table(
    summary: dict, rows: list[dict], src: str, header: str, train: str
) -> str:
    """Appendix table: per distinct tile, in-country pixels covered by both maps, our window
    map's share at t* and the Kalischek map's at 0.65 and at matched area, plus agreement."""
    thr = req(summary, "thresholds_on_map_grid", src=src)
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Mapped cocoa area per AEF tile (\% of its pixels) of our "
        + train
        + r" three-year map (XGBoost, training threshold $t^{*}$ on the 0.01 grid, "
        + f"{thr['ours_t_star'] / 100:.2f}"
        + r") and of the "
        r"Kalischek map at its published threshold (0.65) and at the area-matched threshold ("
        + f"{thr['kalischek_matched'] / 100:.2f}"
        + r"), over the pixels of the study area inside C\^ote d'Ivoire or Ghana that both "
        r"maps cover. "
        r"The Kalischek tiles hold the published map rounded to whole percent, so its "
        r"thresholds apply to the rounded value. "
        r"Agreement is the share of pixels on which the two maps give the same call. The MGRS "
        r"tiles overlap, so the tile rows do not add up; the country and study-area rows count "
        r"every pixel once (first-match partition of the overlaps, as in the study-area "
        r"sample). Mapped cocoa area is a map property, not an area estimate.}",
        r"\label{tab:rq1-kalischek-tiles}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Mapped cocoa area} & \multicolumn{2}{c}{Agreement} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r"Tile & Pixels (M) & Ours $t^{*}$ & Kal.\ 0.65 & Kal.\ AM & at 0.65 & AM \\",
        r"\midrule",
    ]

    def row(name: str, st: dict) -> str:
        if st.get("n", 0) == 0:
            return f"{name} & 0 & -- & -- & -- & -- & -- \\\\"
        return (
            f"{name} & {st['n'] / 1e6:.0f} & {f_pct(st['ours_share_t_star'])} & "
            f"{f_pct(st['kalischek_share_065'])} & {f_pct(st['kalischek_share_matched'])} & "
            f"{f_pct(st['ours_t_star_vs_kalischek_065']['agreement'])} & "
            f"{f_pct(st['ours_matched_vs_kalischek_matched']['agreement'])} \\\\"
        )

    lines.extend(row(r["tile"], req(r, "summary_tile", src=src)) for r in rows)
    lines.append(r"\midrule")
    for c, st in req(summary, "aoi_by_country", src=src).items():
        lines.append(row(COUNTRY_NAME[c], st))
    lines.append(row(r"\textbf{Study area}", req(summary, "aoi", src=src)))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def kalischek_tiles_macros(m: Macros, summary: dict, rows: list[dict], src: str) -> None:
    m.group(f"Per-tile Kalischek comparison from the full C2 map ({src})", prefix="rqOneKalTiles")
    g = lambda *q: req(summary, *q, src=src)  # noqa: E731
    m.add("NTiles", f_int(g("n_tiles")))
    m.add("NPixelsAoi", f"{g('n_pixels_aoi') / 1e9:.2f}")
    thr = g("thresholds_on_map_grid")
    m.add("KalThrMatched", f"{thr['kalischek_matched'] / 100:.2f}")
    for scope, st in (
        ("Aoi", g("aoi")),
        *((c.capitalize(), v) for c, v in g("aoi_by_country").items()),
    ):
        m.add(f"OursShare{scope}", f_pct_tex(st["ours_share_t_star"]))
        m.add(f"KalShareSixtyFive{scope}", f_pct_tex(st["kalischek_share_065"]))
        m.add(f"KalShareMa{scope}", f_pct_tex(st["kalischek_share_matched"]))
        m.add(f"OursOnly{scope}", f_pct_tex(st["ours_only_share_065"]))
        m.add(
            f"AgreementSixtyFive{scope}", f_pct_tex(st["ours_t_star_vs_kalischek_065"]["agreement"])
        )
        m.add(
            f"AgreementMa{scope}", f_pct_tex(st["ours_matched_vs_kalischek_matched"]["agreement"])
        )
        m.add(
            f"KalCocoaCalledByUs{scope}",
            f_pct_tex(st["ours_t_star_vs_kalischek_065"]["kal_cocoa_called_by_us"]),
        )
    tiles = [(r["tile"], req(r, "summary_tile", src=src)) for r in rows]
    tiles = [(t, st) for t, st in tiles if st.get("n", 0) > 0]
    diff = [(st["ours_share_t_star"] - st["kalischek_share_065"], t, st) for t, st in tiles]
    m.add("NTilesOursAbove", f_int(sum(1 for d, _, _ in diff if d > 0)))
    m.add(
        "NTilesOursAboveMa",
        f_int(sum(1 for _, st in tiles if st["ours_share_t_star"] > st["kalischek_share_matched"])),
    )
    dmax = max(diff)
    m.add("MaxDiffTile", dmax[1])
    m.add("MaxDiffOurs", f_pct_tex(dmax[2]["ours_share_t_star"]))
    m.add("MaxDiffKal", f_pct_tex(dmax[2]["kalischek_share_065"]))
    m.add("MaxDiffKalMa", f_pct_tex(dmax[2]["kalischek_share_matched"]))
    agree = min(tiles, key=lambda x: x[1]["ours_t_star_vs_kalischek_065"]["agreement"])
    m.add("MinAgreementTile", agree[0])
    m.add("MinAgreementSixtyFive", f_pct_tex(agree[1]["ours_t_star_vs_kalischek_065"]["agreement"]))
    ag_ma = sorted(st["ours_matched_vs_kalischek_matched"]["agreement"] for _, st in tiles)
    m.add("AgreementMaTileMin", f_pct_tex(ag_ma[0]))
    m.add("AgreementMaTileMedian", f_pct_tex(ag_ma[len(ag_ma) // 2]))


TESSERA_MAP_WINDOWS = ("window_2019-2021", "window_2023-2025")
TESSERA_MAP_MIN_TILE_PX = 5_000_000  # tiles below this many common pixels: no MaxDiff tile


def tessera_maps_macros(
    m: Macros,
    docs: dict[str, tuple[dict, list[dict], str]],
    sites: dict | None = None,
    sites_src: str = "",
    kt_summary: dict | None = None,
    tessera_t_star: float | None = None,
) -> None:
    """AEF vs TESSERA vs Kalischek maps over the study-area pixels all three cover
    (scripts/t1_kalischek_tiles.py --second-maps, one run per window job): mapped cocoa
    area of each map at its training threshold (Kalischek at 0.65) and at the matched-area
    threshold, the AEF-TESSERA cross-tab and agreement, each embedding's agreement with the
    Kalischek map, the share of the study area without a TESSERA value, and the tile with
    the largest AEF-TESSERA difference at t* (tiles with at least TESSERA_MAP_MIN_TILE_PX
    common pixels). Optionally the share of each zoom window of fig:rq4-tessera-maps with a
    TESSERA value (scripts/e7_map_figure.py --tessera, tessera_sites.json).

    Macros \\rqOneTessMaps<Name><Win>. Guards: both window jobs present, each run compares
    against TESSERA maps of the same job, the same tiles in both runs, one training threshold
    per embedding across the windows (one model each), and the AEF t* equal to that of the
    T1 Kalischek comparison when its summary is given, and the TESSERA t* on the map grid
    equal to the TESSERA run's training threshold put on the grid (ceil, as c2_maps does)
    when that is given."""
    if sorted(docs) != sorted(TESSERA_MAP_WINDOWS):
        raise ResultError(
            f"TESSERA map comparison: expected {TESSERA_MAP_WINDOWS}, got {sorted(docs)}"
        )
    thr_seen: dict[str, set[int]] = {"ours_t_star": set(), "second_t_star": set()}
    tiles_seen = []
    for job in TESSERA_MAP_WINDOWS:
        summary, _, src = docs[job]
        sec = req(summary, "second", src=src)
        if req(sec, "label", src=src) != "tessera" or sec.get("embedding") != "tessera":
            raise ResultError(
                f"{src}: second map is {sec.get('label')}/{sec.get('embedding')}, not TESSERA"
            )
        if req(summary, "job", src=src) != job or req(sec, "job", src=src) != job:
            raise ResultError(
                f"{src}: jobs {summary.get('job')} / {sec.get('job')}, expected {job}"
            )
        thr = req(summary, "thresholds_on_map_grid", src=src)
        for k in thr_seen:
            thr_seen[k].add(int(req(thr, k, src=src)))
        tiles_seen.append(tuple(req(summary, "tiles", src=src)))
        if req(summary, "aoi", "n", src=src) <= 0:
            raise ResultError(f"{src}: no study-area pixel covered by all three maps")
    if len(set(tiles_seen)) != 1:
        raise ResultError("TESSERA map comparison: the two window runs cover different tiles")
    for k, v in thr_seen.items():
        if len(v) != 1:
            raise ResultError(
                f"TESSERA map comparison: {k} differs between the windows ({sorted(v)})"
            )
    if kt_summary is not None:
        kt_t = int(req(kt_summary, "thresholds_on_map_grid", "ours_t_star", src="T1 summary"))
        if {kt_t} != thr_seen["ours_t_star"]:
            raise ResultError(
                f"TESSERA map comparison: AEF t* {sorted(thr_seen['ours_t_star'])} differs from "
                f"the T1 Kalischek comparison ({kt_t})"
            )
    if tessera_t_star is not None:
        (grid,) = thr_seen["second_t_star"]
        # ceil onto the 0.01 map grid, as compass_eval.quantise_threshold
        if math.ceil(round(100 * tessera_t_star, 9)) != grid:
            raise ResultError(
                f"TESSERA map comparison: TESSERA map t* {grid / 100:.2f} does not match the "
                f"TESSERA run's training threshold {tessera_t_star:.3f}"
            )
    srcs = ", ".join(docs[j][2] for j in TESSERA_MAP_WINDOWS)
    m.group(
        f"AEF vs TESSERA vs Kalischek maps, common study-area pixels ({srcs})",
        prefix="rqOneTessMaps",
    )
    thr = req(docs[TESSERA_MAP_WINDOWS[0]][0], "thresholds_on_map_grid", src=srcs)
    m.add("TStarAef", f"{thr['ours_t_star'] / 100:.2f}")
    m.add("TStarTess", f"{thr['second_t_star'] / 100:.2f}")
    m.add("NTiles", f_int(len(tiles_seen[0])))
    for job in TESSERA_MAP_WINDOWS:
        summary, rows, src = docs[job]
        a, b = (int(x) for x in job.removeprefix("window_").split("-"))
        w = window_tok(a, b)
        st = req(summary, "aoi", src=src)
        sec = req(summary, "second", src=src)
        m.add(f"NPixels{w}", f"{st['n'] / 1e9:.2f}")
        m.add(f"ExclShare{w}", f_pct_tex(req(sec, "share_aoi_without_second", src=src)))
        thr_w = req(summary, "thresholds_on_map_grid", src=src)
        m.add(f"TMaAef{w}", f"{thr_w['ours_matched'] / 100:.2f}")
        m.add(f"TMaTess{w}", f"{thr_w['second_matched'] / 100:.2f}")
        m.add(f"AefShare{w}", f_pct_tex(st["ours_share_t_star"]))
        m.add(f"TessShare{w}", f_pct_tex(st["second_share_t_star"]))
        m.add(f"KalShare{w}", f_pct_tex(st["kalischek_share_065"]))
        m.add(f"AefShareMa{w}", f_pct_tex(st["ours_share_matched"]))
        m.add(f"TessShareMa{w}", f_pct_tex(st["second_share_matched"]))
        x = st["ours_t_star_vs_second_t_star"]
        m.add(f"Agree{w}", f_pct_tex(x["agreement"]))
        m.add(f"Both{w}", f_pct_tex(x["both"]))
        m.add(f"AefOnly{w}", f_pct_tex(x["ours_only"]))
        m.add(f"TessOnly{w}", f_pct_tex(x["second_only"]))
        m.add(f"AgreeMa{w}", f_pct_tex(st["ours_matched_vs_second_matched"]["agreement"]))
        m.add(f"AgreeKalAef{w}", f_pct_tex(st["ours_t_star_vs_kalischek_065"]["agreement"]))
        m.add(f"AgreeKalTess{w}", f_pct_tex(st["second_t_star_vs_kalischek_065"]["agreement"]))
        tiles = [
            (r["tile"], req(r, "summary_aoi", src=src))
            for r in rows
            if req(r, "summary_aoi", src=src).get("n", 0) >= TESSERA_MAP_MIN_TILE_PX
        ]
        if not tiles:
            raise ResultError(f"{src}: no tile with {TESSERA_MAP_MIN_TILE_PX:,} common pixels")
        t, ts = max(
            tiles, key=lambda x: abs(x[1]["ours_share_t_star"] - x[1]["second_share_t_star"])
        )
        m.add(f"MaxDiffTile{w}", t)
        m.add(f"MaxDiffAef{w}", f_pct_tex(ts["ours_share_t_star"]))
        m.add(f"MaxDiffTess{w}", f_pct_tex(ts["second_share_t_star"]))
    if sites is not None:
        g = lambda *q: req(sites, *q, src=sites_src)  # noqa: E731
        for s in g("sites"):
            st_ = class_tok(s["name"])
            for key, tok in (("tessera_train", "TessTrain"), ("tessera_forward", "TessFwd")):
                m.add(f"Zoom{st_}Valid{tok}", f_pct_tex(req(s, "window_valid", key, src=sites_src)))


PAIR_SETS = ("field_sets", "ghana", "coldci")
PAIR_METRICS = (  # (p_result block, metric, macro tokens, formatter of the values, of the delta)
    ("threshold_free_unit_mean", "auroc", ("Auroc", ""), f_auc, f_signed_auc),
    ("own_t_star", "recall", ("Det", "Ts"), f_pct_tex, f_signed_pp),
    ("matched_area", "recall", ("Det", "Ma"), f_pct_tex, f_signed_pp),
    ("own_t_star", "fpr", ("Com", "Ts"), f_pct_tex, f_signed_pp),
    ("matched_area", "fpr", ("Com", "Ma"), f_pct_tex, f_signed_pp),
)


def pair_macros(
    m: Macros, p: dict, src: str, aef_dir: Path, tessera_dir: Path, d: Design, map_head: str
) -> None:
    """Paired AEF minus TESSERA on the common test sites (scripts/p_aef_tessera.py,
    p_result.json): site-level AUROC on the unit mean probability, detection rate and
    false-positive rate at the training and the area-matched threshold, per classifier of
    the three-year model, window and set (PAIR_SETS). Each side is the product scored on the
    test sites both products hold, with the same bootstrap draws.

    Macros \\rqOnePair<Side><Metric><Head><Set><Win><Op>, Side Aef, Tess or Delta (AEF minus
    TESSERA; with Lo/Hi, rate deltas in percentage points with OneDec twins), Metric Auroc
    (no Op), Det or Com with Op Ts or Ma; \\rqOnePairNSites<Set>, \\rqOnePairNCells<Set>. Guards: the
    file compares the two common-unit runs given here, the map head is in it, every window
    is there for every head in it, and the number of test sites per set is the same in every
    window and head. A small set (no interval in p_result) raises."""
    for key, want in (("aef_run", aef_dir), ("tessera_run", tessera_dir)):
        got = Path(req(p, key, src=src))
        if got.resolve() != want.resolve():
            raise ResultError(f"{src}: {key} is {got}, expected the common-unit run {want}")
    res = req(p, "results", src=src)
    tw = f"{d.train[0]}-{d.train[-1]}"
    heads = [h for h in HEADS if f"{tw}_{h}" in res]
    if map_head not in heads:
        raise ResultError(f"{src}: no results for the map head {map_head} ({tw}_{map_head})")
    m.group(
        f"Paired AEF minus TESSERA on the common test sites, three-year model ({src})",
        prefix="rqOnePair",
    )
    n_sites: dict[str, set[tuple[int, int]]] = {s: set() for s in PAIR_SETS}
    for h in heads:
        ht = HEAD_TOKEN[h]
        for w in d.windows:
            blk = req(res, f"{tw}_{h}", win_key(w), src=src)
            for s in PAIR_SETS:
                b = req(blk, s, src=src)
                if req(b, "small_set", src=src):
                    raise ResultError(f"{src}: {tw}_{h}/{win_key(w)}/{s} is a small set")
                n_sites[s].add((int(req(b, "n_sites", src=src)), int(req(b, "n_cells", src=src))))
                st = SET_TOKEN[s]
                for op, metric, (tok, ot), fmt, dfmt in PAIR_METRICS:
                    v = req(b, op, metric, src=src)
                    name = f"{tok}{ht}{st}{window_tok(*w)}{ot}"
                    m.add(f"Aef{name}", fmt(_num(req(v, "aef", src=src), src)))
                    m.add(f"Tess{name}", fmt(_num(req(v, "tessera", src=src), src)))
                    lo, hi = req(v, "ci95", src=src)
                    delta = (req(v, "delta", src=src), _num(lo, src), _num(hi, src))
                    excl = bool(delta[1] > 0 or delta[2] < 0)
                    if req(v, "excludes_zero", src=src) is not excl:
                        raise ResultError(f"{src}: {name} excludes_zero disagrees with its ci95")
                    m.add_ci(f"Delta{name}", delta, dfmt)
    for s, seen in n_sites.items():
        if len(seen) != 1:
            raise ResultError(f"{src}: {s} has different site counts across inputs {seen}")
        ns, nc = next(iter(seen))
        m.add(f"NSites{SET_TOKEN[s] or 'FieldSets'}", f_int(ns))
        m.add(f"NCells{SET_TOKEN[s] or 'FieldSets'}", f_int(nc))


PAIR_TABLE_SETS = (("field_sets", "Field-survey sets"), ("coldci", "COLD-CI set"))
PAIR_TABLE_ROWS = (
    ("threshold_free_unit_mean", "auroc", "Site AUROC"),
    ("own_t_star", "recall", r"Det.\ $t^{*}$"),
    ("own_t_star", "fpr", r"FPR $t^{*}$"),
    ("matched_area", "recall", "Det.\\ AM"),
    ("matched_area", "fpr", "FPR AM"),
)


def pair_table(p: dict, src: str, d: Design, head: str, header: str) -> str:
    """tab:rq1-pair: paired AEF minus TESSERA on the common test sites (p_result.json) for one
    classifier, training window and last window; call after pair_macros (its guards)."""
    tw = f"{d.train[0]}-{d.train[-1]}"
    wins = [d.windows[0], d.windows[-1]]
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{AEF and TESSERA on the common test sites, the test sites that both products "
        rf"hold, {HEAD_NAME[head]} three-year model trained on {range_tex(*d.train)}. Site "
        r"AUROC: AUROC of the mean probability of each test site (the two products keep "
        r"different pixels inside a site). Det.\ and FPR: detection rate and false-positive "
        r"rate (\%, site level) at each product's training threshold $t^{*}$ and at each "
        r"product's area-matched threshold (AM; reference: the mapped cocoa area of its own "
        r"2019--2021 model at $t^{*}$). $\Delta$: AEF minus TESSERA (AUROC, or percentage points), with its "
        r"paired 95\% interval below, from the same cluster-bootstrap draws over held-out "
        r"blocks for both products. Bold: the interval excludes zero. COLD-CI is circular "
        r"by construction (labels filtered with the Kalischek map), an upper bound.}",
        r"\label{tab:rq1-pair}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        " & "
        + " & ".join(rf"\multicolumn{{3}}{{c}}{{{range_tex(w[0], w[-1])}}}" for w in wins)
        + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Measure & AEF & TESSERA & $\Delta$ & AEF & TESSERA & $\Delta$ \\",
        r"\midrule",
    ]
    res = req(p, "results", f"{tw}_{head}", src=src)
    for si, (s, title) in enumerate(PAIR_TABLE_SETS):
        if si:
            lines.append(r"\addlinespace")
        n = req(res, win_key(wins[0]), s, "n_sites", src=src)
        nc = req(res, win_key(wins[0]), s, "n_cells", src=src)
        lines.append(
            rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title} ({f_int(n)} test sites, "
            rf"{f_int(nc)} held-out blocks)}}}} \\"
        )
        for op, metric, label in PAIR_TABLE_ROWS:
            cells = [label]
            for w in wins:
                v = req(res, win_key(w), s, op, metric, src=src)
                lo, hi = req(v, "ci95", src=src)
                dv = (req(v, "delta", src=src), _num(lo, src), _num(hi, src))
                if metric == "auroc":
                    a, t = f_auc(v["aef"]), f_auc(v["tessera"])
                    fd = [f"{x:+.3f}" for x in dv]
                else:
                    a, t = f_pct(v["aef"]), f_pct(v["tessera"])
                    fd = [
                        f"{100 * x:+.1f}"
                        if abs(round(100 * x, 1)) < 1 and x != 0
                        else f"{100 * x:+.0f}"
                        for x in dv
                    ]
                top = rf"\textbf{{{fd[0]}}}" if dv[1] > 0 or dv[2] < 0 else fd[0]
                ci = rf"{{\tiny[{fd[1]}, {fd[2]}]}}"
                cells += [
                    a,
                    t,
                    rf"\begin{{tabular}}[t]{{@{{}}r@{{}}}}{top}\\[-2pt]{ci}\end{{tabular}}",
                ]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def cost_table(cost: dict, src: str, header: str, map_head: str, train: str) -> str:
    """tab:rq4-cost: wall-clock of every stage of this pipeline on one machine, comparators
    as their papers state them."""
    g = lambda *q: req(cost, *q, src=src)  # noqa: E731
    ev, sw, mp, ac = g("eval"), g("sweep"), g("maps"), g("acquisition")
    ht = HEAD_NAME
    fits = sw["fits"]
    # the MLP fits come last (OPTIONAL_HEADS); until then their rows read pending
    has_mlp = any(f.get("head") == "mlp" for f in fits.values())
    hw = (
        f"{ev['cpu_count']} cores, one {ev['gpu']}, used by the MLP only"
        if has_mlp
        else f"{ev['cpu_count']} cores; the MLP fits are pending"
    )
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Compute cost of the pipeline, measured on one workstation ("
        f"{hw}"
        r"). Fit rows include the grouped five-fold cross-validation and the final fit on all "
        f"{f_int(fits['2019-2021_xgb']['n_train_rows'])}"
        r" training pixels of the three-year model, each scored once out of fold (the "
        r"single-year model stacks the three training years as rows, "
        f"{f_int(fits['2019-2021_pooled_xgb']['n_train_rows'])}"
        r" rows). Map rows are dominated by reading the tiles from a network share ("
        f"{100 * mp['window_2019-2021']['read_frac']:.0f}"
        r"\% of the tile wall-clock of the 2019--2021 three-year map, "
        f"{100 * mp['window_2019-2021']['predict_frac']:.0f}"
        r"\% in the model); the 44 tile files include one duplicate tile. Embedding "
        r"inference is upstream and amortised over every user of the public tile set; the "
        r"acquisition row gives the volume and the download time measured on "
        f"{ac['download']['n_files']}"
        r" tiles, extrapolated to the full set. The comparators are given as their papers "
        r"state them; neither reports GPU-hours.}",
        r"\label{tab:rq4-cost}",
        r"\begin{tabular}{@{}llr@{}}",
        r"\toprule",
        r"Stage & Detail & Wall-clock \\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\textbf{This paper}} \\",
        f"AEF acquisition & {f_int(ac['n_files'])} tiles, {ac['volume_bytes'] / 1e12:.2f}~TB at "
        f"{ac['download']['bytes_per_s'] / 1e6:.0f}~MB/s & {f_hours(ac['download_full_set_extrapolated_s'])} \\\\",
        f"Training-set build & pixel extraction, seven years, all label sets & {f_hours(sw['build_wall_s'])} \\\\",
    ]
    for cfg, label in (
        ("2019-2021", "three-year model, logistic regression"),
        ("2019-2021_rf", "three-year model, random forest"),
        ("2019-2021_xgb", "three-year model, XGBoost"),
        ("2019-2021_mlp", "three-year model, MLP (GPU)"),
        ("2019-2021_pooled", "single-year model, logistic regression"),
        ("2019-2021_pooled_rf", "single-year model, random forest"),
        ("2019-2021_pooled_xgb", "single-year model, XGBoost"),
        ("2019-2021_pooled_mlp", "single-year model, MLP (GPU)"),
    ):
        if cfg not in fits and cfg.endswith("_mlp") and not has_mlp:
            lines.append(f"Fit & {label} & {PENDING} \\\\")
            continue
        lines.append(f"Fit & {label} & {f_hours(fits[cfg]['wall_s'])} \\\\")
    per = ev["per_head"]
    lines.append(
        f"Held-out prediction & all classifiers, {per['xgb']['n_pixels'] / 1e6:.0f}~M pixel-inputs per classifier & "
        f"{f_hours(sum(a['wall_s'] for a in per.values()))} \\\\"
    )
    for job, label in (
        ("window_2019-2021", "three-year model, 2019--2021"),
        ("window_2023-2025", "three-year model, 2023--2025"),
        ("year_2024", "single-year model, 2024"),
        ("year_2025", "single-year model, 2025"),
    ):
        j = mp[job]
        lines.append(
            f"Study-area map & {label}, {ht[j['head']]}, {j['n_tiles']} tile files, "
            f"{j['n_pixels_valid'] / 1e9:.1f}~G pixels & {f_hours(j['wall_s'])} \\\\"
        )
    k = g("comparators", "kalischek2023cocoa")
    o = g("comparators", "orlowski2026submetre")
    lines += [
        r"\addlinespace",
        r"\multicolumn{3}{@{}l}{\textbf{Comparators, as reported}} \\",
        rf"\citet{{kalischek2023cocoa}} & {k['runs']} training runs, hardware not named & "
        rf"$>$\,{k['days_per_run'] * 24}~h each, $>$\,{f_int(k['train_hours_lower_bound'])}~h in all \\",
        rf"\citet{{orlowski2026submetre}} & {o['models']} U-Nets (five per input), at most "
        rf"{o['max_epochs']} epochs & not reported \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def cost_macros(m: Macros, cost: dict, src: str) -> None:
    m.group(f"C1 cost table ({src})", prefix="rqFourCost")
    g = lambda *q: req(cost, *q, src=src)  # noqa: E731
    ev, sw, mp, ac = g("eval"), g("sweep"), g("maps"), g("acquisition")
    m.add("Host", str(ev["host"]))
    m.add("Cores", f_int(ev["cpu_count"]))
    m.add("Gpu", str(ev["gpu"]))
    m.add("AefFiles", f_int(ac["n_files"]))
    m.add("AefTb", f"{ac['volume_bytes'] / 1e12:.2f}")
    m.add("DownloadFiles", f_int(ac["download"]["n_files"]))
    m.add("DownloadGb", f"{ac['download']['bytes'] / 1e9:.0f}")
    m.add("DownloadHours", f"{ac['download']['wall_s'] / 3600:.1f}")
    m.add("DownloadMbs", f"{ac['download']['bytes_per_s'] / 1e6:.0f}")
    m.add("DownloadFullHours", f"{ac['download_full_set_extrapolated_s'] / 3600:.0f}")
    m.add("BuildHours", f"{sw['build_wall_s'] / 3600:.1f}")
    m.add("SweepHours", f"{sw['sweep_wall_s'] / 3600:.1f}")
    for f in sw["fits"].values():
        tok = HEAD_TOKEN[f["head"]] + ("Pooled" if f["mode"] == "pooled" else "Win")
        m.add(f"Fit{tok}Min", f"{f['wall_s'] / 60:.0f}")
        m.add(f"Fit{tok}Hours", f"{f['wall_s'] / 3600:.1f}")
    fit_heads = {f["head"] for f in sw["fits"].values()}
    for h in OPTIONAL_HEADS:  # not fitted yet (merge_heads.py adds them later)
        if h not in fit_heads:
            for mode in ("Win", "Pooled"):
                m.add(f"Fit{HEAD_TOKEN[h]}{mode}Min", PENDING)
                m.add(f"Fit{HEAD_TOKEN[h]}{mode}Hours", PENDING)
    m.add("TrainRows", f_int(sw["fits"]["2019-2021_xgb"]["n_train_rows"]))
    m.add("TrainRowsSingleYear", f_int(sw["fits"]["2019-2021_pooled_xgb"]["n_train_rows"]))
    fit_all = sum(f["wall_s"] for f in sw["fits"].values())
    m.add("FitAllHours", f"{fit_all / 3600:.1f}")
    fit_tree = sum(f["wall_s"] for f in sw["fits"].values() if f["head"] != "mlp")
    m.add("FitNoMlpHours", f"{fit_tree / 3600:.1f}")
    for h, a in ev["per_head"].items():
        m.add(f"Predict{HEAD_TOKEN[h]}Min", f"{a['wall_s'] / 60:.1f}")
        m.add(f"Predict{HEAD_TOKEN[h]}CpuHours", f"{a['cpu_s'] / 3600:.2f}")
    for h in OPTIONAL_HEADS:
        if h not in ev["per_head"]:
            m.add(f"Predict{HEAD_TOKEN[h]}Min", PENDING)
            m.add(f"Predict{HEAD_TOKEN[h]}CpuHours", PENDING)
    m.add("PredictAllMin", f"{sum(a['wall_s'] for a in ev['per_head'].values()) / 60:.0f}")
    for job, j in mp.items():
        kind, span = job.split("_", 1)
        if kind == "window":
            tok = window_tok(*(int(x) for x in span.split("-")))
        else:
            tok = "Year" + year_tok(int(span))
        m.add(f"Map{tok}Hours", f"{j['wall_s'] / 3600:.1f}")
        m.add(f"Map{tok}CpuHours", f"{j['cpu_s'] / 3600:.1f}")
        m.add(f"Map{tok}PeakGib", f"{j['peak_rss_mib'] / 1024:.0f}")
        m.add(f"Map{tok}ReadPct", f_pct_tex(j["read_frac"]))
        m.add(f"Map{tok}ModelPct", f_pct_tex(j["predict_frac"]))
    m.add("MapTiles", f_int(mp["window_2019-2021"]["n_tiles"]))
    m.add("MapPixelsG", f"{mp['window_2019-2021']['n_pixels_valid'] / 1e9:.1f}")
    k = g("comparators", "kalischek2023cocoa")
    m.add("KalRuns", f_int(k["runs"]))
    m.add("KalDaysPerRun", f_int(k["days_per_run"]))
    m.add("KalTrainHoursLower", f_int(k["train_hours_lower_bound"]))
    o = g("comparators", "orlowski2026submetre")
    m.add("OrlowskiModels", f_int(o["models"]))
    m.add("OrlowskiMaxEpochs", f_int(o["max_epochs"]))


# ---------------------------------------------------------------------------- RQ2: E1 commission, E2/E3 shade strata

GHANA_CLASSES = [
    ("cocoa", "Cocoa farms (detection)"),
    ("galamsey", "Mining (galamsey)"),
    ("oil_palm", "Oil palm"),
    ("rubber", "Rubber"),
    ("open_degraded_forest", "Open or degraded forest"),
]
MAP_BG_CLASSES = [("forest", "ForTy2020 forest"), ("worldcover", "WorldCover")]
WINS_RQ2 = ((2019, 2021), (2023, 2025))


def f_rate_ci(v: tuple[float, float, float] | None) -> str:
    """Whole-percent rate with a stacked interval, like f_auc_ci for rates."""
    if v is None:
        return "--"
    ci = rf"{{\tiny[{f_pct(v[1])}, {f_pct(v[2])}]}}"
    return rf"\begin{{tabular}}[t]{{@{{}}r@{{}}}}{f_pct(v[0])}\\[-2pt]{ci}\end{{tabular}}"


def _e4_classes(e4: dict, src: str, set_key: str, op: str) -> dict[str, tuple[float, float, float]]:
    pc = req(e4, "sets", set_key, "headline", "kalischek", op, "per_class_called_cocoa", src=src)
    out = {}
    for cls, v in pc.items():
        lo, hi = req(v, "ci95", src=src)
        out[cls] = (req(v, "point", src=src), _num(lo, src), _num(hi, src))
    return out


def _n_units(res: Res, set_key: str, cls: str) -> str:
    comp = req(res.set(set_key), "composition", src=res.src)
    by = comp.get("by_class", {})
    return f_int(by[cls]["n_units"]) if cls in by else "--"


def rq2_commission_table(
    run: Run,
    e4: dict | None,
    e4_src: str,
    d: Design,
    head: str,
    header: str,
    tessera: Run | None = None,
) -> str:
    """tab:rq2-commission: per-class share of reference units called cocoa, map head, both
    windows at own t* and matched area, plus the Kalischek map on the Ghana units. With the
    TESSERA run, a third block: the same classifier on TESSERA, Ghana units (its own units,
    not paired with the AEF rows)."""
    train = win_years(d.train)
    res = {w: run.result("concat", head, train, win_key(list(w))) for w in WINS_RQ2}
    tres = (
        {w: tessera.result("concat", head, train, win_key(list(w))) for w in WINS_RQ2}
        if tessera
        else None
    )
    kal = (
        {op: _e4_classes(e4, e4_src, "ghana", op) for op in ("kalischek_065", "matched_area")}
        if e4
        else {}
    )
    tr = range_tex(d.train[0], d.train[-1])
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{What is mapped as cocoa: share of the held-out test sites of each class "
        rf"that the {HEAD_NAME[head]} three-year model (trained on {tr}) maps as cocoa, at its "
        r"training threshold $t^{*}$ and at the area-matched threshold (AM), for the training "
        r"window and the later window. Site rule as in Section~\ref{sec:methods-eval} (mean "
        r"probability for points, majority vote for polygons and 2~km squares); intervals are "
        r"cluster-bootstrap percentiles over held-out blocks. The cocoa row is the detection "
        r"rate of the Ghana farms, the other rows are false-positive rates per class. The "
        r"Kalischek columns score the published map (Oct 2018 to Dec 2021 composite) on the "
        r"same Ghana test sites at its threshold 0.65 and at the area-matched threshold; it was "
        r"not scored on the map-derived samples. The mining row also serves the same- and "
        r"shifted-window question of the design (many sites were cocoa in 2021)."
        + (
            rf" TESSERA block: the same {HEAD_NAME[head]} three-year model trained on TESSERA "
            r"embeddings, scored on its own Ghana test sites, which differ from the AEF test "
            r"sites where TESSERA has no embedding; the AEF and TESSERA rows are not paired."
            if tessera
            else ""
        )
        + "}",
        r"\label{tab:rq2-commission}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        rf" & & \multicolumn{{2}}{{c}}{{{range_tex(*WINS_RQ2[0])}}} & \multicolumn{{2}}{{c}}{{{range_tex(*WINS_RQ2[1])}}} & \multicolumn{{2}}{{c}}{{Kalischek}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Reference class & Sites & $t^{*}$ & AM & $t^{*}$ & AM & 0.65 & AM \\",
        r"\midrule",
    ]

    def block(
        title: str,
        set_key: str,
        classes: list[tuple[str, str]],
        with_kal: bool,
        rs: dict[tuple[int, int], Res] = res,
    ) -> None:
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{title}}}}} \\")
        for cls, label in classes:
            cells = [label, _n_units(rs[WINS_RQ2[0]], set_key, cls)]
            for w in WINS_RQ2:
                for op, _ in OPS:
                    cells.append(f_rate_ci(rs[w].classes(set_key, op).get(cls)))
            cells.extend(
                f_rate_ci(kal.get(op, {}).get(cls)) if with_kal else "--"
                for op in ("kalischek_065", "matched_area")
            )
            lines.append(" & ".join(cells) + r" \\")

    block("Ghana field-survey sites", "ghana", GHANA_CLASSES, True)
    lines.append(r"\addlinespace")
    block("Map-derived non-cocoa samples", "map_derived", MAP_BG_CLASSES, False)
    if tres is not None:
        lines.append(r"\addlinespace")
        block("TESSERA, Ghana field-survey sites", "ghana", GHANA_CLASSES, False, tres)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def rq2_commission_macros(
    m: Macros,
    run: Run,
    e4: dict | None,
    e4_src: str,
    d: Design,
    heads: list[str],
    tessera: Run | None = None,
) -> None:
    train = win_years(d.train)
    m.group(
        "E1 per-class share called cocoa (B1 <config_key>/window_<w>.json per_class_called_cocoa)",
        prefix="rqTwoCom",
    )
    for head in heads:
        for w in WINS_RQ2:
            res = run.result("concat", head, train, win_key(list(w)))
            for set_key in ("ghana", "map_derived"):
                for op, ot in OPS:
                    for cls, v in res.classes(set_key, op).items():
                        m.add_ci(
                            f"{class_tok(cls)}{HEAD_TOKEN[head]}{window_tok(*w)}{ot}", v, f_pct_tex
                        )
    if tessera is not None:
        m.group(
            f"E1 per-class share called cocoa, TESSERA ({tessera.root.name} "
            "<config_key>/window_<w>.json per_class_called_cocoa; its own units)",
            prefix="rqTwoComTessera",
        )
        for head in heads:
            for w in WINS_RQ2:
                res = tessera.result("concat", head, train, win_key(list(w)))
                for set_key in ("ghana", "map_derived"):
                    for op, ot in OPS:
                        for cls, v in res.classes(set_key, op).items():
                            m.add_ci(
                                f"{class_tok(cls)}{HEAD_TOKEN[head]}{window_tok(*w)}{ot}",
                                v,
                                f_pct_tex,
                            )
    if e4:
        m.group(
            f"E1 Kalischek per-class share called cocoa on the Ghana units ({e4_src})",
            prefix="rqTwoComKal",
        )
        for op, ot in (("kalischek_065", "SixtyFive"), ("matched_area", "Ma")):
            for cls, v in _e4_classes(e4, e4_src, "ghana", op).items():
                m.add_ci(f"{class_tok(cls)}{ot}", v, f_pct_tex)


SHADE_BLOCKS = [
    (
        "canopy",
        "Canopy (CERSGIS attribute)",
        {
            "closed": "closed",
            "gaps": "gaps in a closed canopy",
            "open": "open",
            "not recorded": "not recorded",
        },
    ),
    (
        "shade_trees_bin",
        "Shade trees on the farm",
        {"0": "0", "1-4": "1--4", "5-9": "5--9", "10+": "10 or more"},
    ),
    ("region", "Region", None),
]
REGION_ABBR = {
    "Ahafo": "Ah",
    "Ashanti": "As",
    "Central": "Ce",
    "Eastern": "Ea",
    "Western": "We",
    "Western North": "WN",
}


def _region_mix(comp: dict[str, int]) -> str:
    n = sum(comp.values())
    top = sorted(comp.items(), key=lambda kv: -kv[1])[:3]
    return ", ".join(f"{REGION_ABBR.get(r, r)} {100 * c / n:.0f}" for r, c in top)


def _rate(rec: dict, col: str) -> tuple[float, float, float]:
    v = rec[col]
    return v["point"], v["ci95"][0], v["ci95"][1]


def rq2_shade_table(e2: dict, src: str, head: str, header: str, d: Design) -> str:
    """tab:rq2-shade: detection of the held-out Ghana farms per shade stratum and region."""
    g = lambda *q: req(e2, *q, src=src)  # noqa: E731
    k1, k2 = (win_key(list(w)) for w in WINS_RQ2)
    b1, b2 = g("heads", head, "inputs", k1, "blocks"), g("heads", head, "inputs", k2, "blocks")
    tr = range_tex(d.train[0], d.train[-1])
    tcd = g("tcd_coverage")
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Detection of the held-out Ghana cocoa farms by shade stratum, region and "
        rf"tree cover density: share of farms mapped as cocoa by the {HEAD_NAME[head]} "
        rf"three-year model (trained on {tr}) in the training window at the training threshold "
        r"$t^{*}$ and in the later window at $t^{*}$ and at the area-matched threshold (AM), "
        r"with cluster-bootstrap intervals over held-out blocks. Strata "
        r"are the CERSGIS survey attributes of each farm (canopy state, number of shade trees). "
        r"Region mix gives the three largest regions of each stratum in percent of its farms: "
        r"shade and region are confounded in this frame, so the region rows are read alongside. "
        r"The tree cover density rows use the Copernicus LCFM pan-tropical TCD 2020 layer "
        r"(10~m; class codes 10 to 100, the upper bounds of ten-percent bins), averaged over "
        r"each farm's pixels; it covers "
        f"{f_int(tcd['n_units_fully_covered'])} of the {f_int(tcd['n_units_total'])}"
        r" held-out farms and is reported for comparability with \citet{orlowski2026submetre}, "
        r"not compared.}",
        r"\label{tab:rq2-shade}",
        r"\begin{tabular}{@{}lrlrrr@{}}",
        r"\toprule",
        rf" & & & {range_tex(*WINS_RQ2[0])} & \multicolumn{{2}}{{c}}{{{range_tex(*WINS_RQ2[1])}}} \\",
        r"\cmidrule(lr){4-4}\cmidrule(lr){5-6}",
        r"Stratum & Farms & Region mix & $t^{*}$ & $t^{*}$ & AM \\",
        r"\midrule",
    ]

    def rows(block: str, title: str, labels: dict[str, str] | None) -> None:
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{{title}}}}} \\")
        for name, rec in b1[block].items():
            label = labels.get(name, name) if labels else name
            r2 = b2[block][name]
            lines.append(
                f"\\quad {label} & {f_int(rec['n_units'])} & {_region_mix(rec['region_composition'])} & "
                f"{f_rate_ci(_rate(rec, 'called_own_t_star'))} & {f_rate_ci(_rate(r2, 'called_own_t_star'))} & "
                f"{f_rate_ci(_rate(r2, 'called_matched_area'))} \\\\"
            )

    for block, title, labels in SHADE_BLOCKS:
        rows(block, title, labels)
        lines.append(r"\addlinespace")
    rows(
        "tcd",
        "Tree cover density 2020 (\\%)",
        {"0-30": "0--30", "30-70": "30--70", ">70": "above 70"},
    )
    lines.append(r"\addlinespace")
    rows("all", "All held-out farms", {"all farms": "all"})
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def rq2_shade_macros(m: Macros, e2: dict, src: str, heads: list[str]) -> None:
    g = lambda *q: req(e2, *q, src=src)  # noqa: E731
    m.group(
        f"E2/E3 shade strata: detection per stratum, region mix, TCD coverage ({src})",
        prefix="rqTwoShade",
    )
    tcd = g("tcd_coverage")
    m.add("TcdUnitsCovered", f_int(tcd["n_units_fully_covered"]))
    m.add("TcdUnitsTotal", f_int(tcd["n_units_total"]))
    for head in heads:
        for w in WINS_RQ2:
            blocks = g("heads", head, "inputs", win_key(list(w)), "blocks")
            for block, recs in blocks.items():
                btok = class_tok(block)
                for name, rec in recs.items():
                    stok = class_tok(
                        name.replace("+", "plus").replace(">", "gt").replace("-", "to")
                    )
                    tok = f"{btok}{stok}{HEAD_TOKEN[head]}{window_tok(*w)}"
                    if w == WINS_RQ2[0] and head == heads[0]:
                        m.add(f"N{btok}{stok}", f_int(rec["n_units"]))
                        if "n_cells" in rec:
                            m.add(f"NCells{btok}{stok}", f_int(rec["n_cells"]))
                        comp = rec["region_composition"]
                        n = sum(comp.values())
                        for r, c in comp.items():
                            m.add(f"Mix{btok}{stok}{class_tok(r)}", f_pct_tex(c / n))
                    for op, ot in OPS:
                        m.add_ci(f"{tok}{ot}", _rate(rec, f"called_{op}"), f_pct_tex)
                    m.add(f"MeanP{tok}", f"{rec['mean_prob']['point']:.2f}")


# ---------------------------------------------------------------------------- RQ2: E0 decision and E6 confusion

CLASS_LABEL = {
    "cocoa": "cocoa",
    "coldci_background": "COLD-CI non-cocoa",
    "galamsey": "mining (galamsey)",
    "oil_palm": "oil palm",
    "rubber": "rubber",
    "degraded_forest": "degraded forest",
    "forest": "forest",
    "worldcover_background": "WorldCover",
    "background": "COLD-CI non-cocoa",
    "open_degraded_forest": "open or degraded forest",
    "worldcover": "WorldCover",
}


def rq2_confusion_table(e6: dict, e0: dict, src: str, head: str, header: str, d: Design) -> str:
    """tab:rq2-confusion (appendix): held-out units by reference class (rows) and the
    multiclass call (columns), training window and forward window."""
    g = lambda *q: req(e6, *q, src=src)  # noqa: E731
    classes = g("classes")
    cols = [CLASS_LABEL.get(c, c) for c in classes]
    tr = range_tex(d.train[0], d.train[-1])
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        rf"\caption{{Multiclass confusion on the held-out test sites: reference class of each "
        rf"site (rows, as labelled in the dataset) against the class the {HEAD_NAME[head]} "
        rf"multiclass model (trained on {tr} on the training pixels of the base model, "
        r"relabelled by label source) assigns by majority of its pixels, for the training "
        r"window and the later window. The COLD-CI non-cocoa polygons carry no class, so their "
        r"row and column stand for non-cocoa land in C\^ote d'Ivoire as a whole; the WorldCover "
        r"samples mix cropland, built-up and bare land. Test-site ids per held-out block are in "
        r"the released table of test sites.}",
        r"\label{tab:rq2-confusion}",
        rf"\begin{{tabular}}{{@{{}}l{'r' * len(classes)}@{{}}}}",
        r"\toprule",
        rf"Reference & \multicolumn{{{len(classes)}}}{{c}}{{Called}} \\",
        rf"\cmidrule(lr){{2-{len(classes) + 1}}}",
        " & ".join([""] + [rf"\rotatebox{{90}}{{{c}}}" for c in cols]) + r" \\",
        r"\midrule",
    ]
    for w in WINS_RQ2:
        blk = g("heads", head, win_key(list(w)).removeprefix("window_"))
        lines.append(
            rf"\multicolumn{{{len(classes) + 1}}}{{@{{}}l}}{{\textbf{{{range_tex(*w)}}}, {f_int(blk['n_units'])} test sites}} \\"
        )
        col_idx = {c: i for i, c in enumerate(blk["cols_call"])}
        for r, row in zip(blk["rows_reference_cls"], blk["matrix"], strict=True):
            cells = [CLASS_LABEL.get(r, r)]
            cells.extend(f_int(row[col_idx[c]]) if c in col_idx else "0" for c in classes)
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def e0_macros(m: Macros, e0: dict, src: str) -> None:
    g = lambda *q: req(e0, *q, src=src)  # noqa: E731
    m.group(
        f"E0 binary vs multiclass: deltas (multiclass minus binary) and the decision ({src})",
        prefix="rqTwoEZero",
    )
    dec = g("e0_decision")
    m.add("Model", dec["rq2_model"])
    m.add("Head", HEAD_NAME[dec["head"]])
    m.add("NClasses", words(len(g("classes"))).lower())
    m.add("NTrainRows", f_int(g("n_training_rows")))
    for cls, n in g("class_pixels").items():
        m.add(f"Pixels{class_tok(cls)}", f_int(n))
    for cls, n in g("class_units").items():
        m.add(f"Units{class_tok(cls)}", f_int(n))
    for head, hres in g("heads").items():
        mc = hres["multiclass"]
        m.add(f"TStar{HEAD_TOKEN[head]}", f"{mc['t_star']:.2f}")
        cv = mc.get("cv")
        if cv:
            m.add(f"OofAuroc{HEAD_TOKEN[head]}", f_auc(cv["cocoa_auroc_oof"]))
            m.add(f"OofMacroF{HEAD_TOKEN[head]}", f_auc(cv["macro_f1_oof_argmax"]))
            for cls, v in cv["per_class_f1_oof_argmax"].items():
                m.add(f"OofF{class_tok(cls)}{HEAD_TOKEN[head]}", f_auc(v))
        for w in WINS_RQ2:
            wres = hres["windows"][win_key(list(w)).removeprefix("window_")]
            for set_key, sres in wres["sets"].items():
                st = SET_TOKEN.get(set_key, class_tok(set_key))
                for key, v in sres["rule"].items():
                    op, ap_lvl = key.split("__auprc_")
                    ot = "Ts" if op == "own_t_star" else "Argmax"
                    at = "UnitMean" if ap_lvl == "unit_mean" else "Pixel"
                    tok = f"{HEAD_TOKEN[head]}{st}{window_tok(*w)}{ot}"
                    if at == "UnitMean":
                        f1 = v["unit_vote_f1_delta"]
                        if f1 is not None:
                            m.add_ci(f"DeltaF{tok}", (f1, *v["unit_vote_f1_ci95"]), f_signed_auc)
                    ap_ = v["auprc_delta"]
                    if ap_ is not None and v["auprc_ci95"][0] is not None:
                        m.add_ci(f"DeltaAuprc{at}{tok}", (ap_, *v["auprc_ci95"]), f_signed_auc)
                    m.add(f"Wins{at}{tok}", "multiclass" if v["multiclass_wins"] else "binary")


# ---------------------------------------------------------------------------- RQ3: transfer table and ladder figure

TRAIN_LABEL = {"civ": "C\\^ote d'Ivoire", "ghana": "Ghana", "all": "both (base model)"}
RQ3_ROWS = ("civ", "ghana", "all")


def _sm_rate(sm: dict, op: str, metric: str, src: str) -> tuple[float, float, float] | None:
    lvl = sm.get("primary_level", "unit_vote")
    row = req(sm, "operating_points", op, lvl, src=src)
    if metric not in row["point"]:
        return None
    lo, hi = row["ci95"][metric]
    if lo is None or hi is None:
        w = row.get("wilson95", {}).get("ci95", {}).get(metric)
        if not w or w[0] is None:
            return None
        lo, hi = w
    return row["point"][metric], lo, hi


def _sm_class(sm: dict, op: str, cls: str, src: str) -> tuple[float, float, float] | None:
    lvl = sm.get("primary_level", "unit_vote")
    pc = req(sm, "operating_points", op, lvl, "per_class_called_cocoa", src=src)
    if cls not in pc or pc[cls]["ci95"][0] is None:
        return None
    return pc[cls]["point"], pc[cls]["ci95"][0], pc[cls]["ci95"][1]


def _sm_auc(sm: dict, src: str) -> tuple[float, float, float] | None:
    tf = req(sm, "threshold_free", "pixel", src=src)
    if "auroc" not in tf["point"] or tf["ci95"]["auroc"][0] is None:
        return None
    return tf["point"]["auroc"], tf["ci95"]["auroc"][0], tf["ci95"]["auroc"][1]


def rq3_transfer_table(
    x2: dict,
    src: str,
    head: str,
    header: str,
    d: Design,
    label: str = "tab:rq3-transfer",
    intro: str = "",
) -> str:
    """tab:rq3-transfer: train on one country, test on the persisted held-out cells of both.
    The TESSERA version (tab:rq3-transfer-tessera) passes its label and a caption intro."""
    g = lambda *q: req(x2, *q, src=src)  # noqa: E731
    tr = range_tex(d.train[0], d.train[-1])
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        rf"\caption{{{intro}Transfer between the countries: {HEAD_NAME[head]} three-year models "
        rf"trained on {tr} with the C\^ote d'Ivoire labels only, the Ghana labels only, or both "
        r"(the base model), scored on the same held-out blocks of both countries. Training "
        r"subsets are taken from the training rows of the base model (labelled sources by "
        r"origin, map-derived non-cocoa samples by the country of the centre of their 2~km "
        r"square), so labels, buffers and held-out blocks are those of the base model; each "
        r"subset has its own cross-validation split and training threshold $t^{*}$. Rates are "
        r"site-level shares with cluster-bootstrap intervals: Det., detection rate (cocoa test "
        r"sites mapped as cocoa), and FPR, false-positive rate (non-cocoa test sites mapped as "
        r"cocoa, overall and per class for Ghana), at each model's training threshold $t^{*}$ "
        r"and at the area-matched threshold (AM: mapped cocoa area matched to that of the "
        r"2019--2021 base model of the same classifier at its $t^{*}$, on the study-area "
        r"sample). The COLD-CI columns are circular for "
        r"the models that trained on COLD-CI and are read as such.}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{6}{c}{Ghana field-survey sites} & \multicolumn{2}{c}{COLD-CI} & CSSVD \\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-10}\cmidrule(lr){11-11}",
        r"Training labels & Threshold & farms Det. & FPR & mining & oil palm & rubber & degr.\ forest & cocoa Det. & FPR & plots Det. \\",
        r"\midrule",
    ]
    for w in WINS_RQ2:
        wk = win_key(list(w)).removeprefix("window_")
        lines.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\textbf{{Input {range_tex(*w)}}}}} \\")
        for cfg in RQ3_ROWS:
            key = f"{cfg}:{head}"
            if key not in g("configs"):
                continue
            sets = g("configs", key, "windows", wk, "sets")
            for op, _ot in OPS:
                gh = sets["ghana"]["summary"]
                cells = [
                    TRAIN_LABEL[cfg] if op == "own_t_star" else "",
                    r"$t^{*}$" if op == "own_t_star" else "AM",
                ]
                cells.append(f_rate_ci(_sm_rate(gh, op, "recall", src)))
                cells.append(f_rate_ci(_sm_rate(gh, op, "fpr", src)))
                cells.extend(
                    f_rate_ci(_sm_class(gh, op, cls, src))
                    for cls in ("galamsey", "oil_palm", "rubber", "open_degraded_forest")
                )
                cc_ = sets["coldci"]["summary"]
                cells.append(f_rate_ci(_sm_rate(cc_, op, "recall", src)))
                cells.append(f_rate_ci(_sm_rate(cc_, op, "fpr", src)))
                cs = sets.get("cssvd", {}).get("summary")
                cells.append(f_rate_ci(_sm_rate(cs, op, "recall", src)) if cs else "--")
                lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def rq3_macros(m: Macros, x2: dict, src: str, heads: list[str], prefix: str = "rqThree") -> None:
    """X1-X4 macros; prefix rqThree for AEF, rqThreeTess for the TESSERA run."""
    g = lambda *q: req(x2, *q, src=src)  # noqa: E731
    m.group(
        f"X1-X4 transfer and ladder: rates per training subset, head, window and set ({src})",
        prefix=prefix,
    )
    bc = g("block_country_counts")
    for k, v in bc.items():
        m.add(class_tok(k), f_int(v))
    for k, v in g("rows_by_country").items():
        m.add(f"Rows{class_tok(k)}", f_int(v))
    for key, cres in g("configs").items():
        cfg, head = key.split(":")
        if head not in heads:
            continue
        ctok = ladder_cfg_tok(cfg) + HEAD_TOKEN[head]
        m.add(f"NRows{ctok}", f_int(cres["n_rows"]))
        if "n_cells" in cres:
            m.add(f"NCells{ctok}", f_int(cres["n_cells"]))
        m.add(f"TStar{ctok}", f"{cres['t_star']:.2f}")
        if "pos_frac" in cres:
            m.add(f"PosFrac{ctok}", f_pct_tex(cres["pos_frac"]))
        if cfg.startswith("ladder_") and cfg.endswith("_s0") and head == heads[0]:
            m.add(f"LadderCells{RUNG_TOK[cfg.split('_')[1]]}", f_int(cres["ghana_cells"]))
            if cfg == "ladder_10_s0":
                m.add("LadderCellsTotal", f_int(cres["ghana_cells_total"]))
        if cres.get("cv"):
            m.add(f"OofAuroc{ctok}", f_auc(cres["cv"]["auroc_oof"]))
        for w in WINS_RQ2:
            wk = win_key(list(w)).removeprefix("window_")
            wres = cres["windows"][wk]
            wtok = ctok + window_tok(*w)
            m.add(f"TMatched{wtok}", f"{wres['thresholds']['matched_area']:.2f}")
            for op, ot in OPS:
                m.add(f"Share{wtok}{ot}", f_pct_tex(wres["mapped_share"][op]))
            for sname, sres in wres["sets"].items():
                st = SET_TOKEN.get(sname, class_tok(sname))
                sm = sres["summary"]
                m.add_ci(f"Auroc{wtok}{st}", _sm_auc(sm, src), f_auc)
                for op, ot in OPS:
                    for metric, mt in (("recall", "Det"), ("fpr", "Com")):
                        m.add_ci(f"{mt}{wtok}{st}{ot}", _sm_rate(sm, op, metric, src), f_pct_tex)
                    if sname == "ghana":
                        for cls in ("galamsey", "oil_palm", "rubber", "open_degraded_forest"):
                            m.add_ci(
                                f"Cls{class_tok(cls)}{wtok}{ot}",
                                _sm_class(sm, op, cls, src),
                                f_pct_tex,
                            )
                dv = sres.get("delta_vs_all")
                if dv:
                    for op, ot in OPS:
                        lvl = sm.get("primary_level", "unit_vote")
                        for metric, mt in (("recall", "Det"), ("fpr", "Com")):
                            dd = (
                                dv["delta"]["operating_points"].get(op, {}).get(lvl, {}).get(metric)
                            )
                            if dd and dd["ci95"][0] is not None:
                                m.add_ci(
                                    f"Delta{mt}{wtok}{st}{ot}",
                                    (dd["point"], *dd["ci95"]),
                                    f_signed_pp,
                                )
    # Ladder rungs averaged over the cell seeds (Ghana held-out set): mean, min and max of
    # the seed points; the 100 percent rung has one seed, the CIV-only rung is 0 percent.
    for head in heads:
        for w in WINS_RQ2:
            wk = win_key(list(w)).removeprefix("window_")
            for op, ot in OPS:
                pts, _ = ladder_points(x2, src, head, wk, op)
                rung_means: dict[str, list[float]] = {}
                for f, pairs in pts.items():
                    rung = "Zero" if f == 0 else RUNG_TOK[str(round(100 * f))]
                    for col, mt in ((0, "Det"), (1, "Com")):
                        vals = [v[col] for v in pairs]
                        base = f"{mt}{HEAD_TOKEN[head]}{window_tok(*w)}Ghana{ot}"
                        tok = f"LadderMean{mt}{rung}{base.removeprefix(mt)}"
                        m.add(tok, f_pct_tex(float(np.mean(vals))))
                        m.add(tok + "Min", f_pct_tex(min(vals)))
                        m.add(tok + "Max", f_pct_tex(max(vals)))
                        m.add(tok + "NSeeds", str(len(vals)))
                        rung_means.setdefault(base, []).append(float(np.mean(vals)))
                # lowest and highest rung mean over the ladder (CIV-only rung included)
                for base, means in rung_means.items():
                    m.add(f"LadderRungMin{base}", f_pct_tex(min(means)))
                    m.add(f"LadderRungMax{base}", f_pct_tex(max(means)))


RUNG_TOK = {"10": "Ten", "25": "TwentyFive", "50": "Fifty", "100": "Hundred"}


def ladder_cfg_tok(cfg: str) -> str:
    """'ladder_25_s1' -> LadderTwentyFiveSOne; other configs as class_tok."""
    if cfg.startswith("ladder_"):
        _, n, s = cfg.split("_")
        return f"Ladder{RUNG_TOK.get(n, class_tok(n))}{class_tok(s)}"
    return class_tok(cfg)


def ladder_points(
    x2: dict, src: str, head: str, wk: str, op: str
) -> tuple[dict[float, list[tuple[float, float]]], tuple[float, float] | None]:
    """Per rung fraction the (detection, commission) points of every seed on the Ghana held-out
    set (at 0.0 the CIV-only rows: config ladder_0, weighted like the rungs, when the run has
    it, else civ for older x2 outputs), and the B1 reference pair."""
    g = lambda *q: req(x2, *q, src=src)  # noqa: E731
    pts: dict[float, list[tuple[float, float]]] = {}
    ref = None
    has_l0 = f"ladder_0:{head}" in g("configs")
    for key, cres in g("configs").items():
        cfg, h = key.split(":")
        if h != head:
            continue
        if cfg == "civ":
            if has_l0:
                continue
            f = 0.0
        elif cfg.startswith("ladder_"):
            f = float(cres["ghana_cell_fraction"])
        elif cfg != "all":
            continue
        sm = cres["windows"][wk]["sets"]["ghana"]["summary"]
        pair = (_sm_rate(sm, op, "recall", src)[0], _sm_rate(sm, op, "fpr", src)[0])
        if cfg == "all":
            ref = pair
        else:
            pts.setdefault(f, []).append(pair)
    return pts, ref


def figure_ladder(x2: dict, src: str, heads: list[str], out: Path) -> None:
    """fig:rq3-ladder: Ghana farm detection and other-land-use commission at own t* on the
    Ghana held-out set against the fraction of Ghana training cells added to the CIV labels,
    one row per window (training and forward)."""
    fig, axes = plt.subplots(len(WINS_RQ2), 2, figsize=(7.2, 2.6 * len(WINS_RQ2)), sharex=True)
    for row, w in enumerate(WINS_RQ2):
        wk = win_key(list(w)).removeprefix("window_")
        for head in heads:
            color, marker = STYLE.get(head, ("#444444", "o"))
            pts, ref = ladder_points(x2, src, head, wk, "own_t_star")
            xs = sorted(pts)
            for col, label in enumerate(
                ("Ghana farms detected (%)", "Ghana false-positive rate (%)")
            ):
                ax = axes[row, col]
                ax.set_title(f"Input {w[0]}\u2013{w[1]}", loc="left", fontsize=8)
                if ref is not None:
                    ax.axhline(100 * ref[col], color=color, ls="--", lw=0.8, alpha=0.7)
                means = [100 * np.mean([v[col] for v in pts[x]]) for x in xs]
                ax.plot(
                    [100 * x for x in xs],
                    means,
                    color=color,
                    marker=marker,
                    label=HEAD_NAME[head],
                    lw=1.2,
                    ms=4,
                )
                for x in xs:
                    for v in pts[x]:
                        ax.plot(
                            100 * x,
                            100 * v[col],
                            color=color,
                            marker=marker,
                            ms=2.5,
                            alpha=0.5,
                            lw=0,
                        )
                ax.set_ylabel(label, fontsize=8)
                if row == len(WINS_RQ2) - 1:
                    ax.set_xlabel("Ghana training blocks added to the Côte d'Ivoire labels (%)")
    axes[0, 0].legend(
        frameon=False, fontsize=7, title="dashed: base model (all rows)", title_fontsize=7
    )
    for ax in axes.ravel():
        ax.set_xticks([0, 10, 25, 50, 100])
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------- TESSERA X2 and L guards


def _repo_path(p: str | Path) -> Path:
    p = Path(p)
    return (p if p.is_absolute() else REPO / p).resolve()


def check_tessera_source(doc: dict, src: str, tessera: Run | None) -> None:
    """A TESSERA x2_transfer.py / l_labels.py result must come from the TESSERA base run of
    --tessera-dir: same run folder (b1_run), same dataset cache, the reference shares of its
    rq1_eval summary (the --results folder they were read from), and its base model mapping
    exactly the reference share at the area-matched threshold (the same study-area sample)."""
    if tessera is None:
        raise ResultError(
            f"{src}: needs the TESSERA run (--tessera-dir) to check where it comes from"
        )
    run_t = tessera.get("run")
    b1_run = req(doc, "b1_run", src=src)
    if _repo_path(b1_run) != _repo_path(run_t):
        raise ResultError(f"{src}: b1_run {b1_run} is not the TESSERA run {run_t} of {tessera.src}")
    cache = req(doc, "cache", src=src)
    if _repo_path(cache) != _repo_path(tessera.get("cache")):
        raise ResultError(f"{src}: cache {cache} is not the cache of {tessera.src}")
    for h, ref in req(doc, "reference_shares", src=src).items():
        if ref != tessera.get("reference_shares", h):
            raise ResultError(
                f"{src}: reference share of {h} differs from {tessera.src} "
                "(read from another --results folder)"
            )
        w = req(ref, "window", src=src)
        share = req(
            doc, "configs", f"all:{h}", "windows", w, "mapped_share", "matched_area", src=src
        )
        if abs(share - req(ref, "share", src=src)) > 1e-6:
            raise ResultError(
                f"{src}: base model {h} maps {share:.6f} of the study-area sample at the "
                f"area-matched threshold, reference share {ref['share']:.6f} "
                "(another --aoi-sample?)"
            )


def _config_heads(doc: dict, src: str) -> set[str]:
    return {k.split(":")[1] for k in req(doc, "configs", src=src)}


def check_same_protocol(
    doc_t: dict, src_t: str, doc_a: dict, src_a: str, keys: tuple[str, ...]
) -> None:
    """The TESSERA result repeats the AEF protocol: the given top-level keys, the heads, and
    where the reference shares come from (same source, window and map grid)."""
    for k in keys:
        if req(doc_t, k, src=src_t) != req(doc_a, k, src=src_a):
            raise ResultError(
                f"{src_t}: {k} differs from the AEF result {src_a} ({doc_t[k]} vs {doc_a[k]})"
            )
    heads_t, heads_a = _config_heads(doc_t, src_t), _config_heads(doc_a, src_a)
    if heads_t != heads_a:
        raise ResultError(
            f"{src_t}: heads {sorted(heads_t)} differ from the AEF result {src_a} ({sorted(heads_a)})"
        )
    for h in sorted(heads_a):
        ref_t = req(doc_t, "reference_shares", h, src=src_t)
        ref_a = req(doc_a, "reference_shares", h, src=src_a)
        for f in ("from", "window", "grid"):
            if ref_t.get(f) != ref_a.get(f):
                raise ResultError(
                    f"{src_t}: reference share {h} {f} {ref_t.get(f)!r} differs from the AEF "
                    f"result {src_a} ({ref_a.get(f)!r})"
                )


# Caption intro of tab:rq3-transfer-tessera and tab:rq4-provenance-tessera ({ref}: AEF label).
TESS_CAPTION_INTRO = (
    r"TESSERA embeddings (128 dimensions per year), same protocol as Table~\ref{{{ref}}}; "
    r"base model, test sites (Table~\ref{{tab:rq1-windows-tessera}}) and area-matched "
    r"reference are those of TESSERA. "
)


X2_PROTOCOL_KEYS = ("training_window", "windows", "bootstrap", "skipped_sets")


def check_x2_tessera(x2_t: dict, src_t: str, x2_a: dict, src_a: str, tessera: Run | None) -> None:
    """Stop unless the TESSERA X2 result comes from the TESSERA run and repeats the AEF
    configs: same subsets, ladder fractions and cell seeds, windows, bootstrap and seed."""
    check_tessera_source(x2_t, src_t, tessera)
    check_same_protocol(x2_t, src_t, x2_a, src_a, X2_PROTOCOL_KEYS)
    cfg_t, cfg_a = req(x2_t, "configs", src=src_t), req(x2_a, "configs", src=src_a)
    if set(cfg_t) != set(cfg_a):
        raise ResultError(
            f"{src_t}: configs differ from the AEF result {src_a}: only TESSERA "
            f"{sorted(set(cfg_t) - set(cfg_a))}, only AEF {sorted(set(cfg_a) - set(cfg_t))}"
        )
    for key, ca in cfg_a.items():
        for f in ("subset", "ghana_cell_fraction", "cell_seed"):
            if cfg_t[key].get(f) != ca.get(f):
                raise ResultError(
                    f"{src_t}: {key} {f} {cfg_t[key].get(f)!r} differs from the AEF result "
                    f"{src_a} ({ca.get(f)!r})"
                )


L_PROTOCOL_KEYS = (
    "training_window",
    "windows",
    "bootstrap",
    "seeds",
    "equal_n",
    "skipped_sets",
)


def check_l_tessera(l_t: dict, src_t: str, l_a: dict, src_a: str, tessera: Run | None) -> None:
    """Stop unless the TESSERA label result comes from the TESSERA run and repeats the AEF
    protocol: seeds, windows, bootstrap, equal n, label sources of the cocoa pool, provenance
    configs (L2, L3) and heads. Sizes may differ (TESSERA has all of them in one run); the
    pool sizes and background rows are TESSERA's own (fewer sites have an embedding)."""
    check_tessera_source(l_t, src_t, tessera)
    check_same_protocol(l_t, src_t, l_a, src_a, L_PROTOCOL_KEYS)
    pools_t = set(req(l_t, "cocoa_pool_caps", src=src_t))
    pools_a = set(req(l_a, "cocoa_pool_caps", src=src_a))
    if pools_t != pools_a:
        raise ResultError(
            f"{src_t}: cocoa pool sources {sorted(pools_t)} differ from the AEF result "
            f"{src_a} ({sorted(pools_a)})"
        )
    prov_t = {k for k in l_t["configs"] if not k.startswith("l1_")}
    prov_a = {k for k in l_a["configs"] if not k.startswith("l1_")}
    if prov_t != prov_a:
        raise ResultError(
            f"{src_t}: provenance configs differ from the AEF result {src_a}: only TESSERA "
            f"{sorted(prov_t - prov_a)}, only AEF {sorted(prov_a - prov_t)}"
        )


# ---------------------------------------------------------------------------- RQ4: L1-L3 label count and provenance

SIZE_TOK = {
    25: "TwentyFive",
    50: "Fifty",
    100: "Hundred",
    250: "TwoFifty",
    500: "FiveHundred",
    1000: "Thousand",
    2000: "TwoThousand",
    5000: "FiveThousand",
    10000: "TenThousand",
}
SOURCE_LABEL = {"coldci": "COLD-CI polygons", "ghana_farm": "Ghana farms", "cssvd": "CSSVD plots"}
SOURCE_TOK = {"coldci": "Coldci", "ghana_farm": "GhanaFarm", "cssvd": "Cssvd"}
SOURCE_STYLE = {"coldci": "s", "ghana_farm": "^", "cssvd": "v"}
L_THRESHOLD_NAME = {
    "own_t_star": "the training threshold",
    "matched_area": "the area-matched threshold",
}


def l_panels(op: str) -> tuple:
    """Figure columns of fig:rq4-labels at one threshold (AUROC is threshold-free)."""
    return (
        ("field_sets", "auroc", None, "Field-survey sets:\npixel AUROC"),
        ("ghana", "recall", op, "Ghana farms detected (%)"),
        ("ghana", "fpr", op, "Ghana false-positive\nrate (%)"),
        ("aoi", "share", op, f"Mapped cocoa area (%)\nat {L_THRESHOLD_NAME[op]}"),
    )


L_PANELS = l_panels("matched_area")


def merge_l_results(base: dict, ext: dict, src_ext: str) -> dict:
    """Add the label-count configs of a later l_labels.py run (more sizes, --only l1) to the
    first run. Both must share the training rows, the pools, the seeds, the held-out sets, the
    bootstrap and the base-model reference; the base model (``all``) is refitted in both and
    must give the same results (model paths aside)."""
    for k in (
        "cocoa_pool_caps",
        "n_background_rows",
        "seeds",
        "training_window",
        "windows",
        "bootstrap",
        "reference_shares",
        "skipped_sets",
        "cache",
        "b1_run",
    ):
        if base.get(k) != ext.get(k):
            raise ResultError(
                f"{src_ext}: {k} differs from the first label run ({ext.get(k)} vs {base.get(k)})"
            )

    def strip(d: Any) -> Any:
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items() if k != "model_path"}
        if isinstance(d, list):
            return [strip(v) for v in d]
        return d

    out = {**base, "configs": dict(base["configs"])}
    for key, cres in ext["configs"].items():
        if key.split(":")[0] == "all":
            if strip(base["configs"].get(key)) != strip(cres):
                raise ResultError(f"{src_ext}: base model {key} differs from the first label run")
            continue
        if key in out["configs"]:
            raise ResultError(f"{src_ext}: config {key} is already in the first label run")
        out["configs"][key] = cres
    out["sizes"] = sorted(set(base["sizes"]) | set(ext["sizes"]))
    return out


def l_cfg_tok(cfg: str) -> str:
    """'l1_n250_s1' -> LOneNTwoFiftySOne; 'l2_ghana_farm' -> LTwoGhanaFarm; 'l3_cssvd_s0' -> LThreeCssvdSZero."""
    part, rest = cfg.split("_", 1)
    ptok = {"l1": "LOne", "l2": "LTwo", "l3": "LThree"}[part]
    if part == "l1":
        n, s = rest.split("_")
        return f"{ptok}N{SIZE_TOK.get(int(n[1:]), class_tok(n[1:]))}{class_tok(s)}"
    if part == "l2":
        return f"{ptok}{SOURCE_TOK[rest]}"
    src, s = rest.rsplit("_", 1)
    return f"{ptok}{SOURCE_TOK[src]}{class_tok(s)}"


def l_value(sm: dict, metric: str, op: str | None, src: str) -> float | None:
    if metric == "auroc":
        v = _sm_auc(sm, src)
        return None if v is None else v[0]
    v = _sm_rate(sm, op, metric, src)
    return None if v is None else v[0]


def l_points(lres: dict, src: str, head: str, wk: str, sname: str, metric: str, op: str | None):
    """L1: {n: [values per seed]}; L2: {source: value}; L3: {source: [values per seed]}; B1 value."""
    l1: dict[int, list[float]] = {}
    l2: dict[str, float] = {}
    l3: dict[str, list[float]] = {}
    ref = None
    for key, cres in lres["configs"].items():
        cfg, h = key.split(":")
        if h != head:
            continue
        if sname == "aoi":
            v = cres["windows"][wk]["mapped_share"].get(op)
        else:
            sm = cres["windows"][wk]["sets"].get(sname, {}).get("summary")
            if sm is None:
                continue
            v = l_value(sm, metric, op, src)
        if v is None:
            continue
        if cfg == "all":
            ref = v
        elif cres["part"] == "l1":
            l1.setdefault(int(cres["n_polygons"]), []).append(v)
        elif cres["part"] == "l2":
            l2[cres["source"]] = v
        elif cres["part"] == "l3":
            l3.setdefault(cres["source"], []).append(v)
    return l1, l2, l3, ref


# TESSERA curve of fig:rq4-labels: palette slot 2 (unused there: no random forest line) and a
# marker no AEF line or label source uses.
TESS_STYLE = ("#eb6834", "X")


def _plot_l1_curve(
    ax: Any,
    lres: dict,
    src: str,
    head: str,
    wk: str,
    sname: str,
    metric: str,
    op: str | None,
    scale: float,
    style: tuple[str, str],
) -> None:
    """One L1 curve (seed points, line through the seed means ending at the base model of the
    same run, dashed base-model line and star at the run's own cocoa pool size)."""
    color, marker = style
    n_all = sum(lres["cocoa_pool_caps"].values())
    l1, _l2, _l3, ref = l_points(lres, src, head, wk, sname, metric, op)
    xs = sorted(l1)
    ax.plot(
        xs + ([n_all] if ref is not None else []),
        [scale * np.mean(l1[x]) for x in xs] + ([scale * ref] if ref is not None else []),
        color=color,
        marker=marker,
        ms=3.5,
        lw=1.2,
    )
    for x in xs:
        for v in l1[x]:
            ax.plot(x, scale * v, color=color, marker=marker, ms=2, alpha=0.45, lw=0)
    if ref is not None:
        ax.axhline(scale * ref, color=color, ls="--", lw=0.8, alpha=0.6)
        ax.plot(n_all, scale * ref, color=color, marker="*", ms=7, lw=0)


def figure_labels(
    lres: dict,
    src: str,
    heads: list[str],
    out: Path,
    op_fig: str = "own_t_star",
    second: tuple[dict, str, str] | None = None,
) -> None:
    """fig:rq4-labels (training threshold) and fig:rq4-labels-matched (area-matched threshold):
    four metrics (columns) against the number of training cocoa polygons (log axis, top axis
    the share of the cocoa pool), one row per window; L1 curve through the seed means with the
    seed points, L2 as one marker per source at its full pool size, L3 as markers at the equal
    n, dashed line the base model of the same head.

    second = (lres, src, head) of the TESSERA run: its L1 curve of that head (seed points,
    mean line ending at its base model, dashed base-model line; no L2/L3 markers) is drawn
    in TESS_STYLE and the legend names the products. Without it the figure is the AEF one."""
    wins = WINS_RQ2
    panels = l_panels(op_fig)
    fig, axes = plt.subplots(len(wins), len(panels), figsize=(7.4, 2.5 * len(wins)), sharex=True)
    caps = lres["cocoa_pool_caps"]
    n_all = sum(caps.values())
    for row, w in enumerate(wins):
        wk = win_key(list(w)).removeprefix("window_")
        for col, (sname, metric, op, label) in enumerate(panels):
            ax = axes[row, col]
            scale = 1.0 if metric == "auroc" else 100.0
            for head in heads:
                color, marker = STYLE.get(head, ("#444444", "o"))
                l1, l2, l3, ref = l_points(lres, src, head, wk, sname, metric, op)
                xs = sorted(l1)
                ax.plot(
                    xs + ([n_all] if ref is not None else []),
                    [scale * np.mean(l1[x]) for x in xs]
                    + ([scale * ref] if ref is not None else []),
                    color=color,
                    marker=marker,
                    ms=3.5,
                    lw=1.2,
                    label=HEAD_NAME[head],
                )
                for x in xs:
                    for v in l1[x]:
                        ax.plot(x, scale * v, color=color, marker=marker, ms=2, alpha=0.45, lw=0)
                if ref is not None:
                    ax.axhline(scale * ref, color=color, ls="--", lw=0.8, alpha=0.6)
                    ax.plot(n_all, scale * ref, color=color, marker="*", ms=7, lw=0)
                for s, v in l2.items():
                    ax.plot(
                        caps[s],
                        scale * v,
                        color=color,
                        marker=SOURCE_STYLE[s],
                        ms=6,
                        mfc="none",
                        lw=0,
                    )
                for s, vs in l3.items():
                    ax.plot(
                        lres["equal_n"],
                        scale * np.mean(vs),
                        color=color,
                        marker=SOURCE_STYLE[s],
                        ms=6,
                        mfc=color,
                        alpha=0.6,
                        lw=0,
                    )
            if second is not None:
                _plot_l1_curve(ax, *second, wk, sname, metric, op, scale, TESS_STYLE)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _p: f"{v:,.0f}" if v >= 1 else f"{v:g}")
            )
            ax.set_title(
                f"Input {w[0]}\u2013{w[1]}", loc="left", fontsize=8, pad=30 if row == 0 else 4
            )
            ax.set_ylabel(label, fontsize=7.5)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=6.5)
            if row == 0:
                top = ax.secondary_xaxis(
                    "top", functions=(lambda n: 100.0 * n / n_all, lambda p: p * n_all / 100.0)
                )
                top.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{v:g}"))
                top.set_xlabel("% of the cocoa polygons", fontsize=6.5)
                top.tick_params(labelsize=6)
            if row == len(wins) - 1:
                ax.set_xlabel("training cocoa polygons")
    # legend: heads (lines) and sources (open markers)
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=STYLE[h][0],
            marker=STYLE[h][1],
            ms=3.5,
            lw=1.2,
            label=HEAD_NAME[h] if second is None else f"{HEAD_NAME[h]}, AEF",
        )
        for h in heads
    ]
    if second is not None:
        handles.append(
            Line2D(
                [],
                [],
                color=TESS_STYLE[0],
                marker=TESS_STYLE[1],
                ms=3.5,
                lw=1.2,
                label=f"{HEAD_NAME[second[2]]}, TESSERA",
            )
        )
    handles += [
        Line2D(
            [],
            [],
            color="#444444",
            marker=SOURCE_STYLE[s],
            ms=6,
            mfc="none",
            lw=0,
            label=f"{SOURCE_LABEL[s]} only",
        )
        for s in SOURCE_STYLE
    ]
    handles.append(
        Line2D(
            [],
            [],
            color="#444444",
            marker="s",
            ms=6,
            mfc="#444444",
            alpha=0.6,
            lw=0,
            label=f"one source, {lres['equal_n']} polygons (filled)",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=6.5,
        title="dashed line and star: base model (all polygons)",
        title_fontsize=6.5,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def rq4_provenance_table(
    lres: dict,
    src: str,
    head: str,
    header: str,
    d: Design,
    label: str = "tab:rq4-provenance",
    intro: str = "",
) -> str:
    """tab:rq4-provenance: positives from one source (L2, all of its polygons) and at equal n
    (L3, mean over the seeds with the seed range), same negatives, every held-out set. The
    TESSERA version (tab:rq4-provenance-tessera) passes its label and a caption intro."""
    tr = range_tex(d.train[0], d.train[-1])
    caps = lres["cocoa_pool_caps"]
    n_eq = lres["equal_n"]
    n_draws = words(len(lres["seeds"])).lower()
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        rf"\caption{{{intro}Label provenance: {HEAD_NAME[head]} three-year models trained on {tr} with "
        r"the cocoa polygons of one label source only and all non-cocoa training rows of the "
        r"base model, scored on the held-out blocks. ``All'' rows use every polygon of the "
        r"source, ``equal $n$'' rows "
        rf"{f_int(n_eq)} polygons drawn from it ({n_draws} draws; mean of the {n_draws} models, range in small "
        r"print). Rates are site-level shares (Det., detection rate; FPR, false-positive rate) "
        r"at each model's training threshold $t^{*}$ and at the area-matched threshold (AM), "
        r"with the mapped cocoa area (\% of the study-area sample) at each threshold in "
        r"parentheses; the area-matched threshold aims at the mapped cocoa area of the "
        r"2019--2021 base model of the same classifier at its $t^{*}$ and cannot go below the "
        r"lowest probability step of the "
        r"map (0.01), so a model whose mapped cocoa area stays more than a point below that of "
        r"the base model is not area-matched. The all rows carry cluster-bootstrap intervals. "
        r"The held-out set of a source is read as circular for the models trained on that "
        r"source. The last rows are the base model trained on every source.}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Ghana field-survey sites} & \multicolumn{2}{c}{COLD-CI} & CSSVD \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}",
        r"Cocoa labels & Threshold (area) & $n$ & farms Det. & FPR & cocoa Det. & FPR & plots Det. \\",
        r"\midrule",
    ]
    cfgs = lres["configs"]

    def cells_ci(sets: dict, op: str) -> list[str]:
        out = []
        for sname, metric in (
            ("ghana", "recall"),
            ("ghana", "fpr"),
            ("coldci", "recall"),
            ("coldci", "fpr"),
            ("cssvd", "recall"),
        ):
            sm = sets.get(sname, {}).get("summary")
            v = _sm_rate(sm, op, metric, src) if sm else None
            out.append(
                "--" if v is None else rf"{f_pct(v[0])}\,{{\tiny[{f_pct(v[1])}, {f_pct(v[2])}]}}"
            )
        return out

    def cells_range(keys: list[str], wk: str, op: str) -> list[str]:
        out = []
        for sname, metric in (
            ("ghana", "recall"),
            ("ghana", "fpr"),
            ("coldci", "recall"),
            ("coldci", "fpr"),
            ("cssvd", "recall"),
        ):
            vals = []
            for k in keys:
                sm = cfgs[k]["windows"][wk]["sets"].get(sname, {}).get("summary")
                if sm:
                    v = _sm_rate(sm, op, metric, src)
                    if v is not None and v[0] is not None:
                        vals.append(v[0])
            if not vals:
                out.append("--")
                continue
            out.append(
                f_pct_tex(float(np.mean(vals))).replace("\\%", "")
                + r"\,{\tiny "
                + f_pct_tex(min(vals)).replace("\\%", "")
                + "--"
                + f_pct_tex(max(vals)).replace("\\%", "")
                + "}"
            )
        return out

    def point(keys: list[str], wk: str, op: str) -> str:
        share = float(np.mean([cfgs[k]["windows"][wk]["mapped_share"][op] for k in keys]))
        return (r"$t^{*}$" if op == "own_t_star" else "AM") + f" ({f_pct_tex(share)})"

    for w in WINS_RQ2:
        wk = win_key(list(w)).removeprefix("window_")
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{Input {range_tex(*w)}}}}} \\")
        for s in SOURCE_TOK:
            key = f"l2_{s}:{head}"
            if key in cfgs:
                sets = cfgs[key]["windows"][wk]["sets"]
                for op, _ot in OPS:
                    first = op == "own_t_star"
                    lines.append(
                        " & ".join(
                            [
                                f"{SOURCE_LABEL[s]}, all" if first else "",
                                point([key], wk, op),
                                f_int(caps[s]) if first else "",
                                *cells_ci(sets, op),
                            ]
                        )
                        + r" \\"
                    )
            keys = sorted(k for k in cfgs if k.startswith(f"l3_{s}_") and k.endswith(f":{head}"))
            if keys:
                for op, _ot in OPS:
                    first = op == "own_t_star"
                    lines.append(
                        " & ".join(
                            [
                                f"{SOURCE_LABEL[s]}, equal $n$" if first else "",
                                point(keys, wk, op),
                                f_int(n_eq) if first else "",
                                *cells_range(keys, wk, op),
                            ]
                        )
                        + r" \\"
                    )
        key = f"all:{head}"
        if key in cfgs:
            sets = cfgs[key]["windows"][wk]["sets"]
            for op, _ot in OPS:
                first = op == "own_t_star"
                lines.append(
                    " & ".join(
                        [
                            "All sources (base model)" if first else "",
                            point([key], wk, op),
                            f_int(sum(caps.values())) if first else "",
                            *cells_ci(sets, op),
                        ]
                    )
                    + r" \\"
                )
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def rq4_labels_macros(
    m: Macros,
    lres: dict,
    src: str,
    heads: list[str],
    prefix: str = "rqFourL",
) -> None:
    """L1-L3 macros; prefix rqFourL for AEF, rqFourTess for the TESSERA run."""
    m.group(f"L1-L3 label count and provenance ({src})", prefix=prefix)
    caps = lres["cocoa_pool_caps"]
    for s, v in caps.items():
        m.add(f"Cap{SOURCE_TOK[s]}", f_int(v))
    m.add("CapTotal", f_int(sum(caps.values())))
    for s, v in caps.items():
        m.add(f"PoolShare{SOURCE_TOK[s]}", f_pct_tex(v / sum(caps.values())))
    m.add("EqualN", f_int(lres["equal_n"]))
    n_all = sum(caps.values())
    for n in lres["sizes"]:
        pct = 100.0 * n / n_all
        m.add(
            f"PoolPctN{SIZE_TOK.get(n, class_tok(str(n)))}",
            f"{pct:.1f}\\%" if pct < 10 else f"{pct:.0f}\\%",
        )
    m.add("NBackgroundRows", f_int(lres["n_background_rows"]))
    m.add("NSeeds", str(len(lres["seeds"])))
    for head, ref in lres.get("reference_shares", {}).items():
        m.add(f"RefShare{HEAD_TOKEN[head]}", f_pct_tex(ref["share"]))
        m.add(f"RefShare{HEAD_TOKEN[head]}OneDec", _f_pct1_tex(ref["share"]))
    for key, cres in lres["configs"].items():
        cfg, head = key.split(":")
        if head not in heads or cfg == "all":
            continue
        ctok = l_cfg_tok(cfg) + HEAD_TOKEN[head]
        m.add(f"TStar{ctok}", f"{cres['t_star']:.2f}")
        if "pos_frac" in cres:
            m.add(f"PosFrac{ctok}", f_pct_tex(cres["pos_frac"]))
        if cres.get("cv"):
            m.add(f"OofAuroc{ctok}", f_auc(cres["cv"]["auroc_oof"]))
        for w in WINS_RQ2:
            wk = win_key(list(w)).removeprefix("window_")
            wres = cres["windows"][wk]
            wtok = ctok + window_tok(*w)
            for op, ot in OPS:
                m.add(f"Share{wtok}{ot}", f_pct_tex(wres["mapped_share"][op]))
            for sname, sres in wres["sets"].items():
                st = SET_TOKEN.get(sname, class_tok(sname))
                sm = sres["summary"]
                m.add_ci(f"Auroc{wtok}{st}", _sm_auc(sm, src), f_auc)
                for op, ot in OPS:
                    for metric, mt in (("recall", "Det"), ("fpr", "Com")):
                        m.add_ci(f"{mt}{wtok}{st}{ot}", _sm_rate(sm, op, metric, src), f_pct_tex)
                dv = sres.get("delta_vs_all")
                if dv:
                    lvl = sm.get("primary_level", "unit_vote")
                    for op, ot in OPS:
                        for metric, mt in (("recall", "Det"), ("fpr", "Com")):
                            dd = (
                                dv["delta"]["operating_points"].get(op, {}).get(lvl, {}).get(metric)
                            )
                            if dd and dd["ci95"][0] is not None:
                                m.add_ci(
                                    f"Delta{mt}{wtok}{st}{ot}",
                                    (dd["point"], *dd["ci95"]),
                                    f_signed_pp,
                                )
                            else:
                                m.add_ci(f"Delta{mt}{wtok}{st}{ot}", None, f_signed_pp)
    # seed means of L1 (per size) and L3 (per source)
    for head in heads:
        for w in WINS_RQ2:
            wk = win_key(list(w)).removeprefix("window_")
            for sname, metric, op, _ in L_PANELS + (
                ("ghana", "recall", "own_t_star", ""),
                ("ghana", "fpr", "own_t_star", ""),
                ("coldci", "recall", "matched_area", ""),
                ("coldci", "fpr", "matched_area", ""),
                ("coldci", "recall", "own_t_star", ""),
                ("coldci", "fpr", "own_t_star", ""),
                ("cssvd", "recall", "matched_area", ""),
                ("cssvd", "recall", "own_t_star", ""),
            ):
                if sname == "aoi":
                    continue  # mapped shares: window-level loop below
                l1, _l2, l3, _ref = l_points(lres, src, head, wk, sname, metric, op)
                st = SET_TOKEN.get(sname, class_tok(sname))
                mt = {"auroc": "Auroc", "recall": "Det", "fpr": "Com"}[metric]
                ot = "" if op is None else dict(OPS)[op]
                fmt = f_auc if metric == "auroc" else f_pct_tex
                for n, vals in l1.items():
                    tok = f"MeanLOneN{SIZE_TOK.get(n, class_tok(str(n)))}{HEAD_TOKEN[head]}{window_tok(*w)}{st}{mt}{ot}"
                    m.add(tok, fmt(float(np.mean(vals))))
                    m.add(tok + "Min", fmt(min(vals)))
                    m.add(tok + "Max", fmt(max(vals)))
                for s, vals in l3.items():
                    tok = f"MeanLThree{SOURCE_TOK[s]}{HEAD_TOKEN[head]}{window_tok(*w)}{st}{mt}{ot}"
                    m.add(tok, fmt(float(np.mean(vals))))
                    m.add(tok + "Min", fmt(min(vals)))
                    m.add(tok + "Max", fmt(max(vals)))
            # seed means of the mapped share of the AOI sample (window level)
            for op, ot in OPS:
                by_n: dict[int, list[float]] = {}
                by_src: dict[str, list[float]] = {}
                for key, cres in lres["configs"].items():
                    if not key.endswith(f":{head}") or cres.get("part") not in ("l1", "l3"):
                        continue
                    share = cres["windows"][wk]["mapped_share"].get(op)
                    if share is None:
                        continue
                    if cres["part"] == "l1":
                        by_n.setdefault(int(cres["n_polygons"]), []).append(share)
                    else:
                        by_src.setdefault(cres["source"], []).append(share)
                for n, vals in by_n.items():
                    tok = f"MeanLOneN{SIZE_TOK.get(n, class_tok(str(n)))}{HEAD_TOKEN[head]}{window_tok(*w)}Share{ot}"
                    m.add(tok, f_pct_tex(float(np.mean(vals))))
                    m.add(tok + "OneDec", _f_pct1_tex(float(np.mean(vals))))
                for s, vals in by_src.items():
                    m.add(
                        f"MeanLThree{SOURCE_TOK[s]}{HEAD_TOKEN[head]}{window_tok(*w)}Share{ot}",
                        f_pct_tex(float(np.mean(vals))),
                    )


# ---------------------------------------------------------------------------- RQ3: X5 distance to the nearest training unit

SET_LABEL = {
    "field_sets": "Field-survey sets",
    "ghana": "Ghana field-survey sites",
    "cssvd": "CSSVD plots",
    "coldci": "COLD-CI set",
    "map_derived": "Map-derived samples",
}
POOL_LABEL = {
    "km_to_all": "all training sites",
    "km_to_civ": "C\\^ote d'Ivoire subset",
    "km_to_ghana": "Ghana subset",
    "km_to_same_source": "same label source",
}


def f_share(x: float) -> str:
    """Share in percent with one decimal; exact zero as 0, below 0.05 percent as <0.1."""
    if x == 0:
        return "0"
    if x < 0.0005:
        return "$<$0.1"
    return f"{100 * x:.1f}"


def rq3_distance_table(x5: dict, src: str, header: str) -> str:
    """Appendix: distance from each held-out unit to the nearest training unit."""
    g = lambda *q: req(x5, *q, src=src)  # noqa: E731
    lines = [
        header,
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Great-circle distance from every test site to the nearest training site, "
        r"by evaluation set and training pool: all training sites of the base model, the "
        r"C\^ote d'Ivoire and Ghana training subsets of Table~\ref{tab:rq3-transfer}, and the "
        r"training sites of the test site's own label source. Training sites sit at their "
        r"polygon centroid, point or plot coordinate, or the centre of their 2~km square; "
        r"labelled test sites at the mean of their held-out pixel centres, map-derived test "
        r"sites at the centre of their square. Median and quartiles in km, and the share of "
        r"test sites within 1~km and 5~km. Held-out blocks are whole hexagons (about 6.5~km "
        r"across, 3.2~km from centre to edge) with a 100~m buffer. A 2~km square that "
        r"straddles the edge of a held-out block keeps its training pixels outside the block and "
        r"its held-out pixels inside under one square key, so the "
        rf"{f_int(g('heldout_block_keys_in_training', 'total'))} map-derived test sites with "
        r"such a key sit at the same centre as a training site and get distance zero; the "
        r"pixels themselves are disjoint.}",
        r"\label{tab:rq3-distance}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Set & Training pool & Sites & Median & Q1--Q3 & $\leq$1~km & $\leq$5~km \\",
        r"\midrule",
    ]
    for sname, blk in g("by_set").items():
        first = True
        for pool, v in blk.items():
            if v.get("n", 0) == 0:
                continue
            lines.append(
                f"{SET_LABEL.get(sname, sname) if first else ''} & {POOL_LABEL.get(pool, pool)} & {f_int(v['n'])} & "
                f"{v['median_km']:.1f} & {v['p25_km']:.1f}--{v['p75_km']:.1f} & {f_share(v['share_within_1km'])}\\% & "
                f"{f_share(v['share_within_5km'])}\\% \\\\"
            )
            first = False
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


E7_MAP_TOK = {"ours_train": "OursTrain", "ours_forward": "OursForward", "kalischek": "Kal"}


def e7_macros(m: Macros, e7: dict, src: str) -> None:
    """fig:rq2-maps: per zoom site and map, the share of the window at or above the map's
    threshold and the share of the site's reference units (class points, or forest and
    COLD-CI cocoa pixels at the forest-edge site) called cocoa."""
    g = lambda *q: req(e7, *q, src=src)  # noqa: E731
    m.group(f"E7 example maps: zoom-site shares ({src})", prefix="rqTwoMaps")
    m.add("TileCiv", g("tiles", "civ"))
    m.add("TileGhana", g("tiles", "ghana"))
    m.add("ZoomKm", f"{g('zoom_km'):g}")
    for s in g("sites"):
        st = class_tok(s["name"])
        if "n_class_points" in s:
            m.add(f"{st}NPoints", f_int(s["n_class_points"]))
        if "n_cocoa_polygons" in s:
            m.add(f"{st}NCocoaPolygons", f_int(s["n_cocoa_polygons"]))
            m.add(f"{st}ForestFraction", f_pct_tex(s["forest_fraction"]))
        for mk, mt in E7_MAP_TOK.items():
            m.add(f"{st}{mt}Window", f_pct_tex(s["window_called"][mk]))
            for what, wt in (
                ("points_called", "Points"),
                ("forest_px_called", "Forest"),
                ("cocoa_polygon_px_called", "CocoaPx"),
            ):
                v = s.get(what, {}).get(mk)
                if v is not None:  # None: no such pixels in the window
                    m.add(f"{st}{mt}{wt}", f_pct_tex(v))


def rq3_distance_macros(m: Macros, x5: dict, src: str) -> None:
    g = lambda *q: req(x5, *q, src=src)  # noqa: E731
    m.group(f"X5 distance to the nearest training unit ({src})", prefix="rqThreeDist")
    m.add("NTrainingUnits", f_int(g("n_training_units")))
    m.add("NHeldoutUnits", f_int(g("n_heldout_units")))
    for sname, blk in g("by_set").items():
        st = SET_TOKEN.get(sname, class_tok(sname))
        for pool, v in blk.items():
            if v.get("n", 0) == 0:
                continue
            pt = class_tok(pool.removeprefix("km_to_"))
            m.add(f"Median{st}{pt}", f"{v['median_km']:.1f}")
            m.add(f"Q{st}{pt}", f"{v['p25_km']:.1f}--{v['p75_km']:.1f}")
            m.add(f"WithinOne{st}{pt}", f_pct_tex(v["share_within_1km"]))
            m.add(f"WithinFive{st}{pt}", f_pct_tex(v["share_within_5km"]))


def generate(
    results: Path,
    paper: Path,
    ceiling_dir: Path | None = None,
    tessera_dir: Path | None = None,
    spec: Path = DEFAULT_SPEC,
    aef_common_dir: Path | None = None,
    tessera_common_dir: Path | None = None,
    e4: Path | None = None,
    trajectory: Path | None = None,
    t3_dir: Path | None = None,
    t7_dir: Path | None = None,
    t1_tiles_dir: Path | None = None,
    t1_tessera_dir: Path | None = None,
    c1_dir: Path | None = None,
    e2_dir: Path | None = None,
    e0_dir: Path | None = None,
    x2_dir: Path | None = None,
    x5_dir: Path | None = None,
    e7_dir: Path | None = None,
    l_dir: Path | None = None,
    l_ext_dir: Path | None = None,
    p_dir: Path | None = None,
    x2_tessera_dir: Path | None = None,
    l_tessera_dir: Path | None = None,
) -> dict[str, Path]:
    run = Run(results, "B1")
    ceiling = optional_run(ceiling_dir, "ceiling (T4)")
    tessera = optional_run(tessera_dir, "TESSERA")
    d = read_design(spec, run)
    git = git_info()
    train = win_years(d.train)
    tr = range_tex(d.train[0], d.train[-1])

    mh_path = results / "map_head_rule.json"
    mh = load_json(mh_path)
    mh_src = rel(mh_path)
    map_head = req(mh, "chosen_head", src=mh_src)
    main_heads = [map_head] if map_head == "lr" else [map_head, "lr"]

    b1 = rel(results)
    src_b1 = [
        f"{b1}/rq1_eval_summary.json",
        f"{b1}/<config_key>/<input>.json",
        f"{b1}/head_comparison.json",
        mh_src,
    ]
    src_ceil = [f"{rel(ceiling_dir)} (ceiling)"] if ceiling_dir else []
    head_all = header_comment(src_b1 + src_ceil, git)
    out: dict[str, Path] = {}
    tdir = paper / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    def write(name: str, text: str) -> None:
        path = paper / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        out[name] = path
        print(f"wrote {path}")

    wrows = window_rows(run, ceiling, d, with_ceiling=True)
    circ = (
        "cocoa polygons are plots with Kalischek $P \\geq 0.65$ and part of the "
        "non-cocoa polygons come from $P \\leq 0.02$, so its rows are circular by construction "
        "and an upper bound. "
    )
    ceil_note = (
        f"Unseen years: years of the scored window outside {tr}. Ceiling: trained and tested "
        f"on {range_tex(d.ceiling[0], d.ceiling[-1])} (same classifiers, held-out blocks and "
        f"area-matched reference){'' if ceiling else '; pending'}. "
    )
    base = common_caption(run, d)
    cap = (
        f"Three-year base model trained once on AEF {tr} and applied unchanged to later "
        f"windows ({HEAD_NAME[map_head]}, the classifier used for the maps, and logistic "
        f"regression; all {heads_word(d)} in Table~\\ref{{tab:rq1-windows-heads}}). "
        "AUROC: pixel AUROC, "
        "95\\% cluster-bootstrap interval below "
        f"({f_int(run.get('seeds', 'n_draws'))} draws over held-out blocks). Det.: detection "
        "rate, the share of cocoa test sites mapped as cocoa; FPR: false-positive rate, the "
        "share of non-cocoa test sites mapped as cocoa (\\%, site level); each at the training "
        "threshold $t^{*}$ and at the area-matched threshold (AM: the threshold at which the "
        f"map labels the same share of the study area as cocoa as the {tr} base-model map of "
        "the same classifier at its $t^{*}$). "
        "Area: mapped cocoa area at $t^{*}$, in \\% of the "
        f"{f_int(aoi_sample_size(run))}-pixel study-area sample. Unseen: years outside {tr}. "
        f"Field-survey sets: {comp_text(run, 'field_sets')}. COLD-CI: "
        f"{comp_text(run, 'coldci')}, circular by construction (labels filtered with the "
        "Kalischek map), an upper bound. Map-derived: ForTy forest and WorldCover samples in "
        f"held-out blocks, {comp_text(run, 'map_derived')}. "
        f"Ceiling: trained and tested on {range_tex(d.ceiling[0], d.ceiling[-1])}"
        f"{'' if ceiling else ' (pending)'}. Bold: highest AUROC where the paired 95\\% "
        "interval of the difference to each other classifier excludes zero."
        + (" " + pending_note(d).rstrip() if d.pending_heads else "")
    )
    blocks = [(s, t, wrows) for s, t in BLOCKS]
    write(
        "tables/rq1_windows.tex",
        main_layout_table(
            blocks,
            main_heads,
            first_col="Window",
            extra_col=("Unseen", ""),
            label="tab:rq1-windows",
            caption=cap,
            header=head_all,
        ),
    )
    for set_key, label, name, desc in (
        ("field_sets", "tab:rq1-windows-heads", "rq1_windows_heads", "the field-survey sets"),
        (
            "ghana",
            "tab:rq1-windows-ghana",
            "rq1_windows_ghana",
            "the Ghana field-survey set (farms and surveyed non-cocoa sites; the set on which "
            "the classifier used for the maps was chosen)",
        ),
        ("coldci", "tab:rq1-windows-coldci", "rq1_windows_coldci", "the COLD-CI set"),
    ):
        cap = (
            f"All {heads_word(d)} classifiers of the three-year model trained on AEF {tr}, "
            f"scored per window on {desc} "
            f"({comp_text(run, set_key)}). "
            + pending_note(d)
            + base
            + ("COLD-CI: " + circ if set_key == "coldci" else "")
            + ceil_note
            + bold_note()
        )
        write(
            f"tables/{name}.tex",
            heads_layout_table(
                set_key,
                wrows,
                d.heads,
                first_col="Window",
                extra_col="Unseen",
                label=label,
                caption=cap,
                header=head_all,
            ),
        )

    yrows = year_rows(run, d, "pooled")
    ycap_base = (
        f"Single-year model: the years {tr} stacked as rows (64 dimensions), each classifier "
        "with its own training threshold $t^{*}$, applied to every year. Train: year inside the "
        "training years. The area-matched threshold uses the mapped cocoa area of the "
        f"{tr} three-year map of the same classifier at its $t^{{*}}$ as reference. "
    )
    write(
        "tables/rq1_years.tex",
        main_layout_table(
            [(s, t, yrows) for s, t in BLOCKS],
            main_heads,
            first_col="Year",
            extra_col=("Train", ""),
            label="tab:rq1-years",
            caption=ycap_base
            + f"All {heads_word(d)} classifiers in Table~\\ref{{tab:rq1-years-heads}}. "
            + pending_note(d)
            + base
            + "Test sites and held-out blocks per set as in Table~\\ref{tab:rq1-windows}; "
            "COLD-CI is circular by construction, an upper bound. " + bold_note(),
            header=head_all,
        ),
    )
    write(
        "tables/rq1_years_heads.tex",
        heads_layout_table(
            "field_sets",
            yrows,
            d.heads,
            first_col="Year",
            extra_col="Train",
            label="tab:rq1-years-heads",
            caption=ycap_base + f"All {heads_word(d)} classifiers, field-survey sets "
            f"({comp_text(run, 'field_sets')}). " + pending_note(d) + base + bold_note(),
            header=head_all,
        ),
    )
    prows = year_rows(run, d, "concat")
    write(
        "tables/rq1_single_year.tex",
        heads_layout_table(
            "field_sets",
            prows,
            d.heads,
            first_col="Year ($\\times$3)",
            extra_col="Unseen",
            label="tab:rq1-single-year-probe",
            caption=(
                "Out-of-distribution probe, not single-year performance: each year's embedding "
                f"repeated three times and fed to the {tr} three-year model, which never saw "
                "three identical years in training; field-survey sets "
                f"({comp_text(run, 'field_sets')}). " + pending_note(d) + base + bold_note()
            ),
            header=head_all,
        ),
    )
    trows = window_rows(tessera, None, d, with_ceiling=False)
    tcap = (
        f"TESSERA embeddings (128 dimensions per year), same protocol as "
        f"Table~\\ref{{tab:rq1-windows}}: trained on {tr}, applied to later windows. "
        + (
            f"Field-survey sets: {comp_text(tessera, 'field_sets')}. "
            if tessera
            else "Pending: the TESSERA run is not available yet. "
        )
        + base
        + bold_note()
    )
    tsrc = [f"{rel(tessera_dir)}" if tessera_dir else "(TESSERA run pending)"]
    if tessera:
        mh_t = load_json(tessera_dir / "map_head_rule.json")
        t_heads = [req(mh_t, "chosen_head", src=rel(tessera_dir / "map_head_rule.json")), "lr"]
        t_heads = list(dict.fromkeys(t_heads))
    else:
        t_heads = main_heads
    write(
        "tables/rq1_windows_tessera.tex",
        main_layout_table(
            [(s, t, trows) for s, t in BLOCKS],
            t_heads,
            first_col="Window",
            extra_col=("Unseen", ""),
            label="tab:rq1-windows-tessera",
            caption=tcap,
            header=header_comment(tsrc, git),
        ),
    )
    tyrows = year_rows(tessera, d, "pooled")
    write(
        "tables/rq1_years_tessera.tex",
        main_layout_table(
            [(s, t, tyrows) for s, t in BLOCKS],
            t_heads,
            first_col="Year",
            extra_col=("Train", ""),
            label="tab:rq1-years-tessera",
            caption=(
                f"TESSERA embeddings (128 dimensions per year), single-year model, same protocol "
                f"as Table~\\ref{{tab:rq1-years}}: the years {tr} stacked as rows, each "
                "classifier with its own training threshold $t^{*}$, applied to every year. "
                "Train: year inside the training years. The area-matched threshold uses the "
                f"mapped cocoa area of the {tr} TESSERA three-year map of the same classifier "
                "at its $t^{*}$ as reference. Test sites as in "
                "Table~\\ref{tab:rq1-windows-tessera}, which differ from the AEF test sites "
                "where TESSERA has no embedding. "
                + ("" if tessera else "Pending: the TESSERA run is not available yet. ")
                + base
                + bold_note()
            ),
            header=header_comment(tsrc, git),
        ),
    )

    figure_windows(wrows, paper / "figures" / "rq1_windows.pdf")
    out["figures/rq1_windows.pdf"] = paper / "figures" / "rq1_windows.pdf"
    print(f"wrote {paper / 'figures' / 'rq1_windows.pdf'}")
    figure_years(yrows, train, paper / "figures" / "rq1_years.pdf")
    out["figures/rq1_years.pdf"] = paper / "figures" / "rq1_years.pdf"
    print(f"wrote {paper / 'figures' / 'rq1_years.pdf'}")

    # ------------------------------------------------------------------ macros
    m = Macros()
    m.group(f"Design and provenance ({b1}/rq1_eval_summary.json, {b1}/holdout_cells.json)")
    m.add("BootDraws", f_int(run.get("seeds", "n_draws")))
    m.add("BootSeed", str(run.get("seeds", "bootstrap")))
    m.add("TrainingSeed", str(run.get("training_seed")))
    hp = results / "holdout_cells.json"
    hcells = load_json(hp)
    n_cells = req(hcells, "n_cells", src=rel(hp))
    if len(req(hcells, "cells", src=rel(hp))) != n_cells:
        raise ResultError(f"{rel(hp)}: n_cells != len(cells)")
    m.add("HoldoutCells", f_int(n_cells))
    m.add("HoldoutResolution", str(req(hcells, "h3_resolution", src=rel(hp))))
    m.add("AoiSample", f_int(aoi_sample_size(run)))

    m.group(f"Map head ({mh_src})")
    m.add("MapHead", HEAD_NAME[map_head])
    m.add("MapHeadKey", map_head)
    top_two = req(mh, "top_two", src=mh_src)
    m.add("MapHeadRunnerUp", HEAD_NAME[top_two[1]])
    ev = req(mh, "evidence", "delta_top_minus_second", src=mh_src)
    lo, hi = req(ev, "ci95", src=mh_src)
    m.add_ci("MapHeadDelta", (req(ev, "point", src=mh_src), lo, hi), f_signed_auc)
    for r in req(mh, "ranking", src=mh_src):
        lo, hi = req(r, "ci95", src=mh_src)
        v = (req(r, "auroc", src=mh_src), lo, hi)
        m.add_ci(f"MapHeadAuroc{HEAD_TOKEN[req(r, 'head', src=mh_src)]}", v, f_auc)
    # absent when the eval ran without a cost log (older evals: only on a tie)
    for h, c in (mh.get("predict_cost") or {}).items():
        m.add(f"MapHeadCostWall{HEAD_TOKEN[h]}", f"{req(c, 'wall_s', src=mh_src):.0f}")
        m.add(f"MapHeadCostCpu{HEAD_TOKEN[h]}", f"{req(c, 'cpu_s', src=mh_src):.0f}")
    m.add("MapHeadTieBroken", "yes" if "tie" in req(mh, "decided_by", src=mh_src) else "no")

    m.group(f"Thresholds and matched-area reference shares ({b1}/rq1_eval_summary.json)")
    for h in HEADS:
        ht = HEAD_TOKEN[h]
        if h in d.pending_heads:
            for name in (f"TStar{ht}", f"TStar{ht}SingleYear", f"RefShare{ht}", f"TStarGrid{ht}"):
                m.add(name, PENDING)
            continue
        cfg = run.config_key("concat", h, train)
        m.add(f"TStar{ht}", f"{req(run.models, cfg, 't_star', src=run.src):.3f}")
        cfg = run.config_key("pooled", h, train)
        m.add(f"TStar{ht}SingleYear", f"{req(run.models, cfg, 't_star', src=run.src):.3f}")
        rs = run.get("reference_shares", h)
        m.add(f"RefShare{ht}", f_pct_tex(req(rs, "share", src=run.src)))
        m.add(f"TStarGrid{ht}", f"{req(rs, 't_star_on_map_grid', src=run.src):.2f}")

    m.group(f"Composition of the evaluation sets ({b1}/rq1_eval_summary.json)")
    composition_macros(m, run)

    m.group(f"Window model on every window ({b1}/<config_key>/window_<a>-<b>.json)")
    for w in d.windows:
        head_macros(m, run, d, "concat", train, win_key(w), window_tok(*w))
    m.group(f"Single-year model per year ({b1}/<config_key>_pooled*/pooled_<year>.json)")
    for y in d.years:
        head_macros(m, run, d, "pooled", train, f"pooled_{y}", f"Year{year_tok(y)}")
    m.group(
        f"Single-year x3 probe, out of distribution ({b1}/<config_key>/single_year_x3_<y>.json)"
    )
    for y in d.years:
        tok = f"Probe{year_tok(y)}"
        head_macros(m, run, d, "concat", train, f"single_year_x3_{y}", tok, probe=True)
    m.group(f"Head versus head, paired AUROC differences ({b1}/head_comparison.json)")
    head_diff_macros(
        m,
        run,
        f"concat_{d.train[0]}-{d.train[-1]}",
        {win_key(w): window_tok(*w) for w in d.windows},
    )
    head_diff_macros(
        m,
        run,
        f"pooled_{d.train[0]}-{d.train[-1]}",
        {f"pooled_{y}": f"Year{year_tok(y)}" for y in d.years},
    )
    cw = win_years(d.ceiling)
    m.group(
        f"Ceiling run, train and test {d.ceiling[0]}-{d.ceiling[-1]} "
        f"({rel(ceiling_dir) if ceiling_dir else 'ceiling dir'}; pending when absent)"
    )
    head_macros(m, ceiling, d, "concat", cw, win_key(d.ceiling), "Ceil")
    ceiling_diff_macros(m, run, ceiling, d)
    m.group(f"TESSERA run ({tsrc[0]}; pending when absent)")
    if tessera:
        composition_macros(m, tessera, prefix="Tessera")
    for w in d.windows:
        head_macros(m, tessera, d, "concat", train, win_key(w), window_tok(*w), prefix="Tessera")
    for y in d.years:
        tok = f"Year{year_tok(y)}"
        head_macros(m, tessera, d, "pooled", train, f"pooled_{y}", tok, prefix="Tessera")
    for h in HEADS:
        ht = HEAD_TOKEN[h]
        t_has = h in run_heads(tessera)
        for mode, suffix in (("concat", ""), ("pooled", "SingleYear")):
            if tessera and t_has:
                cfg = tessera.config_key(mode, h, train)
                t = f"{req(tessera.models, cfg, 't_star', src=tessera.src):.3f}"
            else:
                t = PENDING
            m.add(f"TesseraTStar{ht}{suffix}", t)
        m.add(
            f"TesseraRefShare{ht}",
            f_pct_tex(req(tessera.get("reference_shares", h), "share", src=tessera.src))
            if tessera and t_has
            else PENDING,
        )
    # Each product scored on the other's held-out units (rq1_eval --units-from); the
    # bootstrap draws of the two runs are separate, so differences are point-only.
    m.group(
        "Common-unit runs: AEF on the TESSERA units, TESSERA on the AEF units (pending when absent)"
    )
    for cdir, cname, cprefix in (
        (aef_common_dir, "AEF on the TESSERA units", "AefCommon"),
        (tessera_common_dir, "TESSERA on the AEF units", "TesseraCommon"),
    ):
        crun = optional_run(cdir, cname)
        if crun:
            composition_macros(m, crun, prefix=cprefix)
        for w in d.windows:
            head_macros(m, crun, d, "concat", train, win_key(w), window_tok(*w), prefix=cprefix)
    p_src_list: list[str] = []
    if p_dir is not None and (p_dir / "p_result.json").is_file():
        if aef_common_dir is None or tessera_common_dir is None:
            raise ResultError("p_result.json needs --aef-common-dir and --tessera-common-dir")
        p_path = p_dir / "p_result.json"
        p_doc = load_json(p_path)
        pair_macros(m, p_doc, rel(p_path), aef_common_dir, tessera_common_dir, d, map_head)
        write(
            "tables/rq1_pair.tex",
            pair_table(p_doc, rel(p_path), d, map_head, header_comment([rel(p_path)], git)),
        )
        p_src_list.append(rel(p_path))
    elif p_dir is not None:
        print(f"paired AEF - TESSERA result not found in {p_dir}: rqOnePair macros skipped")
    ksrc = [*p_src_list, labels_rule_macros(m, run), *kalischek_macros(m, results)]
    if trajectory is not None:
        ksrc.append(trajectory_macros(m, trajectory))
    if e4 is not None:
        ksrc.append(e4_macros(m, e4, d.train))
    if t3_dir is not None:
        t3_path = t3_dir / "t3_result.json"
        t3 = load_json(t3_path)
        t3_src = rel(t3_path)
        t3_check_before(t3, t3_src, run, d)
        write(
            "tables/rq1_young_farm.tex",
            young_farm_table(t3, t3_src, run, d, main_heads, header_comment([t3_src], git)),
        )
        young_farm_macros(m, t3, t3_src, run, d)
        ksrc.append(t3_src)
    if t7_dir is not None:
        t7_path = t7_dir / "t7_result.json"
        t7 = load_json(t7_path)
        t7_src = rel(t7_path)
        write(
            "tables/rq1_calibration.tex",
            calibration_table(t7, t7_src, run, d, main_heads, header_comment([t7_src], git)),
        )
        calibration_macros(m, t7, t7_src, run, d)
        ksrc.append(t7_src)
        for name, dest in (
            ("reliability.pdf", "rq1_reliability.pdf"),
            ("mean_prob_shift.pdf", "rq1_mean_prob_shift.pdf"),
        ):
            srcf = t7_dir / name
            if not srcf.is_file():
                raise ResultError(f"missing figure {srcf}")
            (paper / "figures").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(srcf, paper / "figures" / dest)
            out[f"figures/{dest}"] = paper / "figures" / dest
            print(f"copied {srcf} -> {paper / 'figures' / dest}")
    if t1_tiles_dir is not None:
        kt_path = t1_tiles_dir / "summary.json"
        kt = load_json(kt_path)
        kt_rows = load_json(t1_tiles_dir / "per_tile.json")
        kt_src = rel(kt_path)
        write(
            "tables/rq1_kalischek_tiles.tex",
            kalischek_tiles_table(kt, kt_rows, kt_src, header_comment([kt_src], git), tr),
        )
        kalischek_tiles_macros(m, kt, kt_rows, kt_src)
        ksrc.append(kt_src)
    if t1_tessera_dir is not None and all(
        (t1_tessera_dir / j / "summary.json").is_file() for j in TESSERA_MAP_WINDOWS
    ):
        tm_docs = {}
        for j in TESSERA_MAP_WINDOWS:
            p_ = t1_tessera_dir / j / "summary.json"
            tm_docs[j] = (load_json(p_), load_json(t1_tessera_dir / j / "per_tile.json"), rel(p_))
            ksrc.append(rel(p_))
        ts_path = e7_dir / "tessera_sites.json" if e7_dir is not None else None
        ts_doc = load_json(ts_path) if ts_path is not None and ts_path.is_file() else None
        if ts_doc is not None:
            ksrc.append(rel(ts_path))
        tessera_maps_macros(
            m,
            tm_docs,
            ts_doc,
            rel(ts_path) if ts_doc is not None else "",
            kt if t1_tiles_dir is not None else None,
            req(
                tessera.models,
                tessera.config_key("concat", map_head, train),
                "t_star",
                src=tessera.src,
            )
            if tessera
            else None,
        )
    elif t1_tessera_dir is not None:
        print(f"TESSERA map comparison not found in {t1_tessera_dir}: rqOneTessMaps macros skipped")
    e4_doc = load_json(e4) if e4 is not None else None
    e4_src = rel(e4) if e4 is not None else ""
    write(
        "tables/rq2_commission.tex",
        rq2_commission_table(
            run,
            e4_doc,
            e4_src,
            d,
            map_head,
            header_comment(src_b1 + ([e4_src] if e4_src else []) + (tsrc if tessera else []), git),
            tessera if tessera and map_head in t_heads else None,
        ),
    )
    rq2_commission_macros(
        m, run, e4_doc, e4_src, d, main_heads, tessera if tessera and map_head in t_heads else None
    )
    if e2_dir is not None:
        e2_path = e2_dir / "e2_result.json"
        e2 = load_json(e2_path)
        e2_src = rel(e2_path)
        write(
            "tables/rq2_shade.tex",
            rq2_shade_table(e2, e2_src, map_head, header_comment([e2_src], git), d),
        )
        rq2_shade_macros(m, e2, e2_src, main_heads)
        ksrc.append(e2_src)
    if e0_dir is not None and (e0_dir / "e0_result.json").is_file():
        e0_path = e0_dir / "e0_result.json"
        e0 = load_json(e0_path)
        e6 = load_json(e0_dir / "e6_confusion.json")
        e0_src = rel(e0_path)
        write(
            "tables/rq2_confusion.tex",
            rq2_confusion_table(
                e6,
                e0,
                rel(e0_dir / "e6_confusion.json"),
                req(e0, "e0_decision", "head", src=e0_src),  # the run's first head (the map head)
                header_comment([rel(e0_dir / "e6_confusion.json")], git),
                d,
            ),
        )
        e0_macros(m, e0, e0_src)
        ksrc.append(e0_src)
    elif e0_dir is not None:
        print(
            f"E0 result not found in {e0_dir}: tab:rq2-confusion and the rqTwoEZero macros skipped"
        )
    x2 = x2_src = None
    if x2_dir is not None and (x2_dir / "x2_result.json").is_file():
        x2_path = x2_dir / "x2_result.json"
        x2 = load_json(x2_path)
        x2_src = rel(x2_path)
        write(
            "tables/rq3_transfer.tex",
            rq3_transfer_table(x2, x2_src, map_head, header_comment([x2_src], git), d),
        )
        rq3_macros(m, x2, x2_src, main_heads)
        figure_ladder(x2, x2_src, main_heads, paper / "figures" / "rq3_ladder.pdf")
        out["figures/rq3_ladder.pdf"] = paper / "figures" / "rq3_ladder.pdf"
        print(f"wrote {paper / 'figures' / 'rq3_ladder.pdf'}")
        ksrc.append(x2_src)
    elif x2_dir is not None:
        print(
            f"X2 result not found in {x2_dir}: tab:rq3-transfer, fig:rq3-ladder and the rqThree macros skipped"
        )
    if x2_tessera_dir is not None and (x2_tessera_dir / "x2_result.json").is_file():
        x2t_path = x2_tessera_dir / "x2_result.json"
        x2t = load_json(x2t_path)
        x2t_src = rel(x2t_path)
        if x2 is None or x2_src is None:
            raise ResultError(
                f"{x2t_src}: needs the AEF X2 result (--x2-dir) to check its protocol"
            )
        check_x2_tessera(x2t, x2t_src, x2, x2_src, tessera)
        write(
            "tables/rq3_transfer_tessera.tex",
            rq3_transfer_table(
                x2t,
                x2t_src,
                map_head,
                header_comment([x2t_src], git),
                d,
                label="tab:rq3-transfer-tessera",
                intro=TESS_CAPTION_INTRO.format(ref="tab:rq3-transfer"),
            ),
        )
        rq3_macros(m, x2t, x2t_src, main_heads, prefix="rqThreeTess")
        ksrc.append(x2t_src)
    elif x2_tessera_dir is not None:
        print(
            f"TESSERA X2 result not found in {x2_tessera_dir}: tab:rq3-transfer-tessera and "
            "the rqThreeTess macros skipped"
        )
    if x5_dir is not None and (x5_dir / "x5_result.json").is_file():
        x5_path = x5_dir / "x5_result.json"
        x5 = load_json(x5_path)
        x5_src = rel(x5_path)
        write(
            "tables/rq3_distance.tex", rq3_distance_table(x5, x5_src, header_comment([x5_src], git))
        )
        rq3_distance_macros(m, x5, x5_src)
        ksrc.append(x5_src)
    if l_dir is not None and (l_dir / "l_result.json").is_file():
        l_path = l_dir / "l_result.json"
        l_res = load_json(l_path)
        l_src = rel(l_path)
        l_ext_src = None
        if l_ext_dir is not None and (l_ext_dir / "l_result.json").is_file():
            ext_path = l_ext_dir / "l_result.json"
            l_res = merge_l_results(l_res, load_json(ext_path), rel(ext_path))
            l_ext_src = rel(ext_path)
        elif l_ext_dir is not None:
            print(
                f"WARNING: label-count extension not found in {l_ext_dir}; sizes {l_res['sizes']} only"
            )
        l_heads = [h for h in d.heads if any(k.endswith(f":{h}") for k in l_res["configs"])]
        l_t = l_t_src = l_second = None
        if l_tessera_dir is not None and (l_tessera_dir / "l_result.json").is_file():
            lt_path = l_tessera_dir / "l_result.json"
            l_t = load_json(lt_path)
            l_t_src = rel(lt_path)
            check_l_tessera(l_t, l_t_src, l_res, l_src, tessera)
            if f"all:{map_head}" not in l_t["configs"]:
                raise ResultError(f"{l_t_src}: no {map_head} models (the map head)")
            l_second = (l_t, l_t_src, map_head)
        elif l_tessera_dir is not None:
            print(
                f"TESSERA label result not found in {l_tessera_dir}: its curve in fig:rq4-labels, "
                "tab:rq4-provenance-tessera and the rqFourTess macros skipped"
            )
        write(
            "tables/rq4_provenance.tex",
            rq4_provenance_table(
                l_res,
                l_src,
                map_head if map_head in l_heads else (l_heads or d.heads)[0],
                header_comment([l_src], git),
                d,
            ),
        )
        figure_labels(
            l_res, l_src, l_heads, paper / "figures/rq4_labels.pdf", "own_t_star", l_second
        )
        print(f"wrote {paper / 'figures/rq4_labels.pdf'}")
        figure_labels(
            l_res,
            l_src,
            l_heads,
            paper / "figures/rq4_labels_matched.pdf",
            "matched_area",
            l_second,
        )
        print(f"wrote {paper / 'figures/rq4_labels_matched.pdf'}")
        rq4_labels_macros(m, l_res, l_src, l_heads)
        ksrc.append(l_src)
        if l_ext_src is not None:
            ksrc.append(l_ext_src)
        if l_t is not None and l_t_src is not None:
            write(
                "tables/rq4_provenance_tessera.tex",
                rq4_provenance_table(
                    l_t,
                    l_t_src,
                    map_head,
                    header_comment([l_t_src], git),
                    d,
                    label="tab:rq4-provenance-tessera",
                    intro=TESS_CAPTION_INTRO.format(ref="tab:rq4-provenance"),
                ),
            )
            rq4_labels_macros(m, l_t, l_t_src, l_heads, prefix="rqFourTess")
            ksrc.append(l_t_src)
    elif l_dir is not None:
        if l_tessera_dir is not None and (l_tessera_dir / "l_result.json").is_file():
            raise ResultError(
                f"{rel(l_tessera_dir / 'l_result.json')}: needs the AEF label result (--l-dir) "
                "to check its protocol"
            )
        print(
            f"L result not found in {l_dir}: tab:rq4-provenance, fig:rq4-labels and the rqFourL macros skipped"
        )
    if e7_dir is not None and (e7_dir / "sites.json").is_file():
        e7_path = e7_dir / "sites.json"
        e7_macros(m, load_json(e7_path), rel(e7_path))
        ksrc.append(rel(e7_path))
    if c1_dir is not None:
        c1_path = c1_dir / "cost.json"
        c1 = load_json(c1_path)
        c1_src = rel(c1_path)
        write(
            "tables/rq4_cost.tex",
            cost_table(c1, c1_src, header_comment([c1_src], git), map_head, tr),
        )
        cost_macros(m, c1, c1_src)
        ksrc.append(c1_src)
    ksrc.append(study_area_macros(m, spec))
    ksrc.append(tessera_coverage_macros(m))
    header = header_comment([*src_b1, f"{b1}/holdout_cells.json", *ksrc, *src_ceil, *tsrc], git)
    write("results_all.tex", header + "\n" + RESULTS_ALL_NOTE + "\n" + m.render("").lstrip("\n"))
    used = used_macros(paper, m.names)
    write("results.tex", m.render(header, keep=used))
    print(
        f"{len(m.names)} macros"
        + ("" if used is None else f", {len(used)} used by the paper (results.tex)")
    )
    return out


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "v2":
        # three-product set-up (G runs): explicit sources file, own outputs (paper_tables_v2.py)
        import paper_tables_v2

        paper_tables_v2.main(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=REPO / "data/results/B1_aef")
    ap.add_argument("--ceiling-dir", type=Path, default=REPO / "data/results/T4_aef")
    ap.add_argument("--tessera-dir", type=Path, default=REPO / "data/results/B1_tessera")
    ap.add_argument("--paper", type=Path, default=REPO / "paper_srs")
    ap.add_argument(
        "--aef-common-dir", type=Path, default=REPO / "data/results/B1_aef_on_tessera_units"
    )
    ap.add_argument(
        "--tessera-common-dir", type=Path, default=REPO / "data/results/B1_tessera_on_aef_units"
    )
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    ap.add_argument("--e4", type=Path, default=REPO / "data/results/E4_kalischek/e4_result.json")
    ap.add_argument(
        "--trajectory",
        type=Path,
        default=REPO / "data/results/B1_aef/young_farm_trajectory/trajectory_tables.json",
    )
    ap.add_argument("--t3-dir", type=Path, default=REPO / "data/results/T3_young_farm")
    ap.add_argument("--t7-dir", type=Path, default=REPO / "data/results/T7_calibration")
    ap.add_argument("--t1-tiles-dir", type=Path, default=REPO / "data/results/T1_kalischek_tiles")
    ap.add_argument(
        "--t1-tessera-dir",
        type=Path,
        default=REPO / "data/results/T1_tessera_tiles",
        help="t1_kalischek_tiles.py --second-maps runs, one subfolder per window job",
    )
    ap.add_argument("--c1-dir", type=Path, default=REPO / "data/results/C1_cost")
    ap.add_argument("--e2-dir", type=Path, default=REPO / "data/results/E2_shade")
    ap.add_argument("--e0-dir", type=Path, default=REPO / "data/results/E0_multiclass")
    ap.add_argument("--x2-dir", type=Path, default=REPO / "data/results/X2_transfer")
    ap.add_argument("--x5-dir", type=Path, default=REPO / "data/results/X5_distance")
    ap.add_argument("--e7-dir", type=Path, default=REPO / "data/results/E7_maps")
    ap.add_argument("--l-dir", type=Path, default=REPO / "data/results/L_labels")
    ap.add_argument(
        "--l-ext-dir",
        type=Path,
        default=REPO / "data/results/L_labels_ext",
        help="later label-count run with more sizes, merged into --l-dir",
    )
    ap.add_argument(
        "--p-dir",
        type=Path,
        default=REPO / "data/results/P_aef_tessera",
        help="scripts/p_aef_tessera.py output (paired AEF - TESSERA on the common test sites)",
    )
    ap.add_argument(
        "--x2-tessera-dir",
        type=Path,
        default=REPO / "data/results/X2_transfer_tessera",
        help="scripts/x2_transfer.py on the TESSERA base run (skipped when absent)",
    )
    ap.add_argument(
        "--l-tessera-dir",
        type=Path,
        default=REPO / "data/results/L_labels_tessera",
        help="scripts/supplement/l_labels.py on the TESSERA base run, all sizes (skipped when absent)",
    )
    args = ap.parse_args()
    generate(
        args.results,
        args.paper,
        args.ceiling_dir,
        args.tessera_dir,
        args.spec,
        aef_common_dir=args.aef_common_dir,
        tessera_common_dir=args.tessera_common_dir,
        e4=args.e4,
        trajectory=args.trajectory,
        t3_dir=args.t3_dir,
        t7_dir=args.t7_dir,
        t1_tiles_dir=args.t1_tiles_dir,
        t1_tessera_dir=args.t1_tessera_dir,
        c1_dir=args.c1_dir,
        e2_dir=args.e2_dir,
        e0_dir=args.e0_dir,
        x2_dir=args.x2_dir,
        x5_dir=args.x5_dir,
        e7_dir=args.e7_dir,
        l_dir=args.l_dir,
        l_ext_dir=args.l_ext_dir,
        p_dir=args.p_dir,
        x2_tessera_dir=args.x2_tessera_dir,
        l_tessera_dir=args.l_tessera_dir,
    )


if __name__ == "__main__":
    main()
