"""T7 (experiments.yaml rq1_temporal.T7): calibration check per window.

For the --heads (default xgb) of one or more sweep runs (products): the concat window
model trained on the spec's training window (config key e.g. 2019-2021_xgb) on every
window input, and the pooled single-year model (2019-2021_pooled_xgb) on every year
(--kinds window,pooled). Per-pixel probabilities are recomputed from the cache and the
model joblib exactly as rq1_eval does (rq1_eval.load_holdout, drop_classes, inputs_for,
predict); the own t* comes from <results>/<config_key>/<input>.json
["thresholds"]["own_t_star"]. --drop-classes (e.g. galamsey) drops held-out classes as
rq1_eval --drop-classes does and must equal each --results output's list (checked).

Per (model, input) and per set, field sets (Ghana farms and points, CSSVD held-out
plots) and the COLD-CI set separately:
    reliability   10 equal-width probability bins [0, 0.1), ..., [0.9, 1.0]: pixel count,
                  mean predicted probability, observed cocoa fraction
    ece           expected calibration error, sum over bins of n_b / N * |obs_b - pred_b|
    brier         mean (p - y)^2 over pixels
    mean_prob     mean predicted probability of cocoa and background, per pixel and per
                  unit (mean of the unit means)
Pixel-level calibration on these sets depends on their class mix (the field sets are
mostly cocoa pixels, COLD-CI is about balanced); the numbers describe calibration on
these held-out samples, not on the landscape.

Outputs (data/results/T7_calibration/)
    t7_result.json        compass_eval.write_result
    t7_summary.txt        ECE, Brier and mean probability per class per input
    reliability.pdf       rows: field sets, COLD-CI; one column per product, kind and
                          head; one line per window or year; diagonal
    mean_prob_shift.pdf   mean probability of cocoa and background pixels per window
                          (window models) and per year (pooled models), own t* dashed;
                          with several --product, the RQ1 figure across products
    reliability_<p>.pdf, mean_prob_shift_<p>.pdf
                          with several --product also one pair per product (four
                          columns, readable at paper width; <p> = lower-case label)

Usage:
    uv run python scripts/supplement/t7_calibration.py --run RUN --results GH_aef \
        --drop-classes galamsey [--heads xgb] [--out DIR]
    uv run python scripts/supplement/t7_calibration.py --drop-classes galamsey --kinds window \
        --product AEF=RUN_A,GH_aef --product TESSERA=RUN_T,GH_tessera \
        --product OlmoEarth=RUN_O,GH_olmo --out data/results/T7_calibration_G
    uv run python scripts/supplement/t7_calibration.py --replot   # figures only, from t7_result.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402

# The old capped B1 inputs, named in the help text only (--run/--results or --product required)
RUN = REPO / "data/aef/yrwindow_20261011_091359"
B1 = REPO / "data/results/B1_aef"
N_BINS = 10
KINDS = {"window": "concat", "pooled": "pooled"}  # figure column kind -> model mode
CAL_SETS = {
    "field_sets": ("ghana_cocoa_holdout", "ghana_bg_holdout", "cssvd_cocoa_holdout"),
    "coldci": ("coldci_cocoa_holdout", "coldci_bg_holdout"),
}
SET_LABEL = {"field_sets": "field sets", "coldci": "COLD-CI set"}
# palette: dataviz reference instance (categorical slots 1-2, blue sequential ramp)
C_COCOA, C_BG, C_INK = "#2a78d6", "#eb6834", "#52514e"
SEQ = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Calibration metrics (pure; tested on synthetic data)
# --------------------------------------------------------------------------------------
def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Equal-width bins on [0, 1]; p = 1.0 falls in the last bin. Empty bins carry
    n 0 and NaN mean / observed fraction."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    idx = np.clip(np.floor(p * n_bins).astype(np.int64), 0, n_bins - 1)
    n = np.bincount(idx, minlength=n_bins).astype(np.int64)
    sp = np.bincount(idx, weights=p, minlength=n_bins)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_pred = np.where(n > 0, sp / n, np.nan)
        obs = np.where(n > 0, sy / n, np.nan)
    return {
        "edges": np.linspace(0, 1, n_bins + 1).tolist(),
        "n": n.tolist(),
        "mean_pred": mean_pred.tolist(),
        "obs_frac": obs.tolist(),
    }


def ece(bins: dict) -> float:
    n = np.asarray(bins["n"], dtype=np.float64)
    m = n > 0
    gap = np.abs(np.asarray(bins["obs_frac"])[m] - np.asarray(bins["mean_pred"])[m])
    return float((n[m] / n.sum() * gap).sum())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def class_means(p: np.ndarray, y: np.ndarray, pixel_unit: np.ndarray | None = None) -> dict:
    """Mean probability of cocoa (y = 1) and background (y = 0) pixels, and with
    pixel_unit the mean of the unit means per class."""
    p, y = np.asarray(p, float), np.asarray(y)
    out = {
        "pixel": {
            "cocoa": float(p[y == 1].mean()) if (y == 1).any() else None,
            "background": float(p[y == 0].mean()) if (y == 0).any() else None,
        }
    }
    if pixel_unit is not None:
        nu = int(pixel_unit.max()) + 1
        cnt = np.bincount(pixel_unit, minlength=nu)
        um = np.bincount(pixel_unit, weights=p, minlength=nu) / np.maximum(cnt, 1)
        uy = np.zeros(nu, dtype=np.int64)
        uy[pixel_unit] = y
        ok = cnt > 0
        out["unit"] = {
            "cocoa": float(um[ok & (uy == 1)].mean()) if (ok & (uy == 1)).any() else None,
            "background": float(um[ok & (uy == 0)].mean()) if (ok & (uy == 0)).any() else None,
        }
    return out


def calibration_block(p: np.ndarray, y: np.ndarray, pixel_unit: np.ndarray | None = None) -> dict:
    b = reliability_bins(p, y)
    return {
        "n_pixels": len(p),
        "n_cocoa_pixels": int((np.asarray(y) == 1).sum()),
        "reliability": b,
        "ece": ece(b),
        "brier": brier(p, y),
        "mean_prob": class_means(p, y, pixel_unit),
    }


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def ramp(n: int) -> list[str]:
    idx = np.round(np.linspace(0, len(SEQ) - 1, n)).astype(int)
    return [SEQ[i] for i in idx]


def label_of(input_key: str) -> str:
    return input_key.removeprefix("window_").removeprefix("pooled_")


def column_title(col: dict, n_products: int) -> str:
    what = "window model" if col["kind"] == "window" else "pooled single-year"
    head = f"{col['head']}, {what}"
    return f"{col['product']}\n{head}" if n_products > 1 else head


def _style(ax) -> None:
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def product_slug(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum()) or "product"


def write_figures(res: dict, columns: list[dict], out: Path) -> list[Path]:
    """reliability.pdf and mean_prob_shift.pdf with every column, and with several
    products also one pair per product (reliability_<slug>.pdf, mean_prob_shift_<slug>.pdf),
    whose four columns stay readable at paper width. Returns the files written."""
    paths = [out / "reliability.pdf", out / "mean_prob_shift.pdf"]
    plot_reliability(res, columns, paths[0])
    plot_mean_shift(res, columns, paths[1])
    products = list(dict.fromkeys(c["product"] for c in columns))
    if len(products) > 1:
        for p in products:
            cols = [c for c in columns if c["product"] == p]
            rel = out / f"reliability_{product_slug(p)}.pdf"
            shift = out / f"mean_prob_shift_{product_slug(p)}.pdf"
            plot_reliability(res, cols, rel, title_prefix=f"{p}: ")
            plot_mean_shift(res, cols, shift, title_prefix=f"{p}: ")
            paths += [rel, shift]
    return paths


def plot_reliability(res: dict, columns: list[dict], path: Path, title_prefix: str = "") -> None:
    """Rows: field sets, COLD-CI set; one column per (product, head, kind)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_prod = len({c["product"] for c in columns})
    nc = len(columns)
    fig, axes = plt.subplots(
        2, nc, figsize=(3.25 * nc + 0.5, 6.6), sharex=True, sharey=True, squeeze=False
    )
    for r, set_name in enumerate(CAL_SETS):
        for c, col in enumerate(columns):
            ax = axes[r, c]
            rec = res[col["product"]][col["config_key"]]
            ins = list(rec["inputs"])
            if col["kind"] == "pooled":
                ins = sorted(ins)
            ax.plot([0, 1], [0, 1], color=C_INK, lw=1, ls=":", zorder=1)
            for ik, colr in zip(ins, ramp(len(ins)), strict=True):
                b = rec["inputs"][ik]["sets"][set_name]["reliability"]
                m = np.asarray(b["n"]) > 0
                ax.plot(
                    np.asarray(b["mean_pred"])[m],
                    np.asarray(b["obs_frac"])[m],
                    color=colr,
                    lw=2,
                    marker="o",
                    ms=4,
                    label=label_of(ik),
                )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(color="#e6e5e1", lw=0.6)
            _style(ax)
            if r == 0:
                ax.set_title(column_title(col, n_prod), fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{SET_LABEL[set_name]}\nobserved cocoa fraction")
            if r == 1:
                ax.set_xlabel("mean predicted probability")
            first_of_kind = all(
                columns[j]["kind"] != col["kind"] for j in range(c)
            )  # one legend per kind
            if r == 0 and first_of_kind:
                ax.legend(
                    fontsize=7,
                    frameon=False,
                    title="window" if col["kind"] == "window" else "year",
                    title_fontsize=7,
                    loc="lower right",
                )
    fig.suptitle(
        f"{title_prefix}Reliability on held-out pixels (10 bins; dotted: perfect calibration)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mean_shift(res: dict, columns: list[dict], path: Path, title_prefix: str = "") -> None:
    """Rows: field sets, COLD-CI set; one column per (product, head, kind); y axis shared."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_prod = len({c["product"] for c in columns})
    nc = len(columns)
    fig, axes = plt.subplots(2, nc, figsize=(3.25 * nc + 0.5, 6.2), sharey=True, squeeze=False)
    for r, set_name in enumerate(CAL_SETS):
        for c, col in enumerate(columns):
            ax = axes[r, c]
            rec = res[col["product"]][col["config_key"]]
            ins = list(rec["inputs"])
            if col["kind"] == "pooled":
                ins = sorted(ins)
            x = np.arange(len(ins))
            for cls, colr in (("cocoa", C_COCOA), ("background", C_BG)):
                v = [rec["inputs"][ik]["sets"][set_name]["mean_prob"]["pixel"][cls] for ik in ins]
                ax.plot(x, v, color=colr, lw=2, marker="o", ms=5, label=f"{cls} pixels")
            t = rec["t_star"]
            ax.axhline(t, color=C_INK, lw=1, ls="--")
            ax.text(x[-1], t, f" t* {t:.2f}", va="bottom", ha="right", fontsize=7, color=C_INK)
            ax.set_xticks(x, [label_of(i) for i in ins], rotation=45, ha="right", fontsize=7)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", color="#e6e5e1", lw=0.6)
            _style(ax)
            if r == 0:
                ax.set_title(column_title(col, n_prod), fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{SET_LABEL[set_name]}\nmean predicted probability")
            if r == 0 and c == 0:
                ax.legend(fontsize=7, frameon=False, loc="center left")
    fig.suptitle(
        f"{title_prefix}Mean cocoa probability of held-out cocoa and background pixels "
        "(dashed: own t*)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_product(text: str) -> tuple[str, Path, Path]:
    """'OlmoEarth=RUN,RESULTS' -> ('OlmoEarth', Path(RUN), Path(RESULTS))."""
    name, sep, rest = text.partition("=")
    parts = rest.split(",")
    if not sep or not name.strip() or len(parts) != 2 or not all(p.strip() for p in parts):
        raise SystemExit(f"--product {text!r}: want NAME=RUN,RESULTS")
    return name.strip(), Path(parts[0].strip()), Path(parts[1].strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    import rq1_eval as rq

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=None, help=f"run folder (old B1: {RUN})")
    p.add_argument(
        "--results", type=Path, default=None, help=f"its own-unit rq1_eval output (old B1: {B1})"
    )
    p.add_argument(
        "--name", default=None, help="product label of --run (default: its run_config embedding)"
    )
    p.add_argument(
        "--product",
        action="append",
        default=[],
        metavar="NAME=RUN,RESULTS",
        help="one product per use, columns in this order (instead of --run/--results)",
    )
    p.add_argument(
        "--heads",
        default="xgb,lr",
        help="comma list of heads (default xgb,lr, the heads rq1_paper_tables reads)",
    )
    p.add_argument(
        "--kinds",
        default="window,pooled",
        help="comma list of model kinds: window (concat window model), pooled (single-year)",
    )
    p.add_argument(
        "--drop-classes",
        default=None,
        help="held-out classes dropped before the sets, as rq1_eval --drop-classes; must "
        "equal each --results output's list (e.g. galamsey)",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output folder (old B1: data/results/T7_calibration)",
    )
    p.add_argument("--chunk", type=int, default=262_144)
    p.add_argument("--replot", action="store_true", help="redraw the figures from t7_result.json")
    a = p.parse_args(argv)
    if a.replot:
        return a
    if a.product and (a.run or a.results or a.name):
        raise SystemExit("give either --run/--results [--name] or --product, not both")
    if a.product:
        a.products = [parse_product(t) for t in a.product]
    elif a.run is not None and a.results is not None:
        name = a.name
        if name is None:
            cfg = json.loads((a.run / "run_config.json").read_text())
            name = cfg.get("embedding", "aef")
        a.products = [(name, a.run, a.results)]
    else:
        raise SystemExit("give --run and --results, or one --product NAME=RUN,RESULTS per product")
    names = [n for n, _, _ in a.products]
    if len(set(names)) != len(names):
        raise SystemExit(f"product names repeat: {names}")
    a.heads = rq.parse_heads(a.heads)
    a.kinds = list(dict.fromkeys(k.strip() for k in a.kinds.split(",") if k.strip()))
    if not a.kinds or not set(a.kinds) <= set(KINDS):
        raise SystemExit(f"--kinds: a comma subset of {list(KINDS)}")
    a.drop_classes = rq.parse_drop_classes(a.drop_classes)
    return a


def load_result(path: Path) -> tuple[dict, list[dict]]:
    """(per-product results, figure columns) of a t7_result.json; a file written before
    the multi-product version (one 'models' block of the AEF run) reads as product 'aef'
    with its four columns."""
    doc = json.loads(path.read_text())
    if "products" in doc:
        return doc["products"], doc["columns"]
    res = {"aef": doc["models"]}
    old = {
        ("xgb", "window"): "2019-2021_xgb",
        ("lr", "window"): "2019-2021",
        ("xgb", "pooled"): "2019-2021_pooled_xgb",
        ("lr", "pooled"): "2019-2021_pooled",
    }
    cols = [
        {"product": "aef", "head": h, "kind": k, "config_key": key}
        for (h, k), key in old.items()
        if key in res["aef"]
    ]
    return res, cols


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def calibrate_product(
    run: Path, results: Path, heads: list[str], kinds: list[str], dropped: list[str], chunk: int
) -> tuple[dict, dict, dict]:
    """Calibration blocks of one product: {config_key: ...}, data paths, class drop."""
    import compass_eval as ce
    import joblib
    import rq1_eval as rq

    rq.check_results_drop(results, dropped, run=run)
    spec = rq.load_spec(rq.DEFAULT_SPEC)
    train = rq.training_years(spec)
    models = {
        (h, k): rq.find_model(run, h, KINDS[k], train) for h in heads for k in kinds
    }  # every joblib checked before the long load
    run_cfg = json.loads((run / "run_config.json").read_text())
    cache = cc.remap_path(run_cfg["dataset_cache"])
    years = rq.resolve_years(run, cache)
    log(f"Loading held-out arrays of {run} ...")
    hold = rq.load_holdout(cache, years, chunk)
    class_drop = rq.drop_classes(hold, dropped, chunk) if dropped else None
    comp_keys = [k for ks in CAL_SETS.values() for k in ks]
    missing = [k for k in comp_keys if k not in hold.X]
    if missing:
        raise SystemExit(f"{cache}: no held-out pixels in {missing}")
    set_es = {}
    for name, ks in CAL_SETS.items():
        m = [hold.meta[k] for k in ks]
        set_es[name] = ce.make_eval_set(
            np.concatenate([np.full(len(hold.X[k]), rq.COMPONENTS[k], np.int8) for k in ks]),
            np.concatenate([x["units"] for x in m]),
            np.concatenate([x["sources"] for x in m]),
            np.concatenate([x["cells"] for x in m]),
            np.concatenate([x["cls"] for x in m]),
        )
    res: dict[str, dict] = {}
    for (head, kind), m in models.items():
        key = m["config_key"]
        pipe = joblib.load(m["path"])
        inputs = [i for i in rq.inputs_for(m, years, None, False) if i.kind in ("window", "year")]
        t_star = None
        res[key] = {
            "head": head,
            "kind": kind,
            "mode": m["mode"],
            "train_window": list(m["years"]),
            "inputs": {},
        }
        for inp in inputs:
            doc = json.loads((results / key / f"{inp.key}.json").read_text())
            ts = float(doc["thresholds"]["own_t_star"])
            if t_star is not None and abs(ts - t_star) > 1e-12:
                raise SystemExit(f"{key}: own t* differs between inputs")
            t_star = ts
            probs = {k: rq.predict(pipe, hold.X[k], years, inp, chunk) for k in comp_keys}
            sets_out = {}
            for name, ks in CAL_SETS.items():
                es = set_es[name]
                pr = np.concatenate([probs[k] for k in ks])
                sets_out[name] = {
                    "composition": ce.composition(es),
                    **calibration_block(pr, es.y, es.pixel_unit),
                    "share_above_t_star": {
                        "cocoa": float((pr[es.y == 1] >= ts).mean()),
                        "background": float((pr[es.y == 0] >= ts).mean()),
                    },
                }
                mp = sets_out[name]["mean_prob"]["pixel"]
                log(
                    f"{key} {inp.key} {name}: ECE {sets_out[name]['ece']:.3f} Brier "
                    f"{sets_out[name]['brier']:.3f} mean P cocoa {mp['cocoa']:.3f} bg "
                    f"{mp['background']:.3f}"
                )
            res[key]["inputs"][inp.key] = {"years": list(inp.years), "sets": sets_out}
            del probs
        res[key]["t_star"] = t_star
    paths = {"run": str(run), "cache": str(cache), "results": str(results)}
    return res, paths, {"class_drop": class_drop, "training_seed": run_cfg.get("seed")}


def main(argv: list[str] | None = None) -> None:
    import compass_eval as ce
    import rq1_eval as rq

    a = parse_args(argv)
    if a.replot:
        res, columns = load_result(a.out / "t7_result.json")
        write_figures(res, columns, a.out)
        return
    t0 = time.time()
    spec = rq.load_spec(rq.DEFAULT_SPEC)
    train = rq.training_years(spec)
    for _name, run, results in a.products:  # every product checked before the first load
        rq.check_results_drop(results, a.drop_classes, run=run)
        for h in a.heads:
            for k in a.kinds:
                rq.find_model(run, h, KINDS[k], train)
    a.out.mkdir(parents=True, exist_ok=True)
    res: dict[str, dict] = {}
    data_paths: dict[str, dict] = {}
    extra: dict[str, dict] = {}
    columns: list[dict] = []
    for name, run, results in a.products:
        res[name], data_paths[name], extra[name] = calibrate_product(
            run, results, a.heads, a.kinds, a.drop_classes, a.chunk
        )
        for kind in a.kinds:  # figure columns: products in order, then kind, then head
            for head in a.heads:
                key = next(
                    k for k, v in res[name].items() if v["head"] == head and v["kind"] == kind
                )
                columns.append({"product": name, "head": head, "kind": kind, "config_key": key})
    payload = {
        "experiment": ["T7"],
        "bins": {"n_bins": N_BINS, "kind": "equal width on [0, 1], pixel level"},
        "ece_definition": "sum_b n_b / N * |observed cocoa fraction_b - mean predicted_b|",
        "note": "pixel-level calibration on held-out samples; depends on the class mix of "
        "each set; field sets = Ghana farms + points + CSSVD held-out plots",
        "drop_classes": a.drop_classes or None,
        "class_drop": {n: e["class_drop"] for n, e in extra.items()},
        "columns": columns,
        "products": res,
        # the first product's blocks under the pre-multi-product key, which
        # rq1_paper_tables.py reads (calibration table and macros)
        "models_product": a.products[0][0],
        "models": res[a.products[0][0]],
    }
    ce.write_result(
        a.out / "t7_result.json",
        payload,
        spec["version"],
        {"products": data_paths, "drop_classes": a.drop_classes or None},
        {"training": {n: e["training_seed"] for n, e in extra.items()}},
        started=t0,
    )
    lines = [
        "T7: calibration per window / year (pixel level, 10 equal-width bins).",
        "ECE / Brier / mean P of cocoa pixels / mean P of background pixels (pixel level);",
        "unit-level class means in t7_result.json.",
        "",
    ]
    for name, pres in res.items():
        for key, r in pres.items():
            lines.append(f"{name} {key} ({r['head']}, {r['mode']}, own t* {r['t_star']:.3f})")
            lines.append(f"  {'input':<18} " + "".join(f"{SET_LABEL[s]:>40}" for s in CAL_SETS))
            for ik, v in r["inputs"].items():
                cells = []
                for s in CAL_SETS:
                    b = v["sets"][s]
                    mp = b["mean_prob"]["pixel"]
                    cells.append(
                        f"{b['ece']:.3f} / {b['brier']:.3f} / {mp['cocoa']:.3f} / "
                        f"{mp['background']:.3f}"
                    )
                lines.append(f"  {ik:<18} " + "".join(f"{c:>40}" for c in cells))
            lines.append("")
    (a.out / "t7_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    write_figures(res, columns, a.out)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
