"""Seed spread of the single-fit models (2026-12-15): the RQ3 models trained on labels from one
country (x2_transfer configs civ and ghana) and the RQ4 pixel-cap and unweighted models
(l_ablation configs of the px and weighting axes, with base).

Seed 0 is the run the paper reports (XG_<p>, AG_<p>). Head seeds 1 and 2 were fitted with the
same seed-0 run, results, folds, draws, reference shares and label subsets; only the head's
random_state differs (x2_transfer / l_ablation --head-seed N --allow-seed-override, into
XGH_<p>_hs<N> and AGH_<p>_hs<N>). Per product, config, window and set, this script takes the
range (max minus min) over the three seeds of

    rq3: site AUROC, and the detection rate and false-positive rate at the area-matched
         threshold, on the sets ghana, field_sets and coldci;
    rq4: pixel AUROC and site AUROC on the sets field_sets and coldci;

and writes every range plus the largest per group to <out>/seed_spread.json and a summary to
<out>/seed_spread.txt. It refuses a seed run whose head seed is not the one its folder names,
or whose folds, draws, subsets or reference shares differ from seed 0's.

    uv run python scripts/seed_spread_single_fits.py --root data/results \\
        --out data/results/SEEDS_single_fits
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq1_paper_tables as T

PRODUCTS = {"aef": "AEF", "tessera": "TESSERA", "olmo": "OlmoEarth"}
SEED0 = {
    "rq3": "h200_xg/XG_{p}",
    "rq4": "h200_ag/AG_{p}",
}
SEEDN = {"rq3": "XGH_{p}_hs{n}", "rq4": "AGH_{p}_hs{n}"}
FILE = {"rq3": "x2_result.json", "rq4": "ablation_result.json"}
RQ3_CFGS = ("civ:xgb", "ghana:xgb")
RQ3_SETS = ("ghana", "field_sets", "coldci")
RQ4_SETS = ("field_sets", "coldci")
WINDOWS = ("2019-2021", "2023-2025")


def load(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


def tf(sm: dict, level: str) -> float | None:
    v = sm["threshold_free"][level]["point"]["auroc"]
    return None if v is None else float(v)


def rq3_values(doc: dict, src: str) -> dict:
    out = {}
    for cfg in RQ3_CFGS:
        c = doc["configs"][cfg]
        for w in WINDOWS:
            for s in RQ3_SETS:
                sm = c["windows"][w]["sets"][s]["summary"]
                out[cfg, w, s, "site_auroc"] = tf(sm, "unit_mean")
                for metric in ("recall", "fpr"):
                    r = T._sm_rate(sm, "matched_area", metric, src)
                    out[cfg, w, s, f"{metric}_ma"] = None if r is None else float(r[0])
    return out


def rq4_configs(doc: dict) -> list[str]:
    cfgs = []
    for e in doc["entries"]:
        if e["axis"] in ("px", "weighting") and e["config"] not in cfgs:
            cfgs.append(e["config"])
    return cfgs


def rq4_values(doc: dict, src: str) -> dict:
    out = {}
    for cfg in rq4_configs(doc):
        c = doc["configs"][f"{cfg}:xgb"]
        for w in WINDOWS:
            for s in RQ4_SETS:
                sm = c["windows"][w]["sets"][s]["summary"]
                out[cfg, w, s, "pixel_auroc"] = tf(sm, "pixel")
                out[cfg, w, s, "site_auroc"] = tf(sm, "unit_mean")
    return out


def head_seeds(doc: dict, kind: str) -> set:
    if kind == "rq3":
        return {doc["configs"][c].get("head_seed") for c in RQ3_CFGS}
    return {
        v.get("head_seed") for k, v in doc["configs"].items() if k.split(":")[0] in rq4_configs(doc)
    }


def same_setup(a: dict, b: dict, kind: str, src: str) -> None:
    """Folds, draws, subsets and reference shares must be seed 0's."""
    for key in ("bootstrap", "training_window"):
        if key in a and a.get(key) != b.get(key):
            raise SystemExit(f"{src}: {key} differs from seed 0")
    # the seed-0 runs also fitted lr; the head-seed runs fit xgb only: compare xgb's shares
    ra, rb = a.get("reference_shares"), b.get("reference_shares")
    if ra is not None and (rb is None or ra.get("xgb") != rb.get("xgb")):
        raise SystemExit(f"{src}: reference_shares (xgb) differs from seed 0")
    if kind == "rq3":
        for cfg in RQ3_CFGS:
            for k in ("n_rows", "n_units_by_source", "n_cells", "subset", "weight_mode"):
                if a["configs"][cfg].get(k) != b["configs"][cfg].get(k):
                    raise SystemExit(f"{src}: {cfg} {k} differs from seed 0")
    else:
        for cfg in rq4_configs(b):
            ka = a["configs"].get(f"{cfg}:xgb", {})
            kb = b["configs"][f"{cfg}:xgb"]
            for k in ("n_rows", "units_kept"):
                if k in kb and ka.get(k) != kb.get(k):
                    raise SystemExit(f"{src}: {cfg} {k} differs from seed 0")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--products", default="aef,tessera,olmo")
    args = ap.parse_args()
    res: dict = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "sources": {}, "ranges": {}}
    lines = []
    for kind in ("rq3", "rq4"):
        fn = rq3_values if kind == "rq3" else rq4_values
        for p in args.products.split(","):
            docs = {}
            for n in (0, 1, 2):
                rel = (SEED0[kind] if n == 0 else SEEDN[kind]).format(p=p, n=n) + "/" + FILE[kind]
                doc = load(args.root / rel)
                hs = head_seeds(doc, kind)
                if hs != {n}:
                    raise SystemExit(f"{rel}: head seeds {hs}, expected {{{n}}}")
                docs[n] = (doc, rel)
                res["sources"][f"{kind}/{p}/hs{n}"] = rel
            for n in (1, 2):
                same_setup(docs[n][0], docs[0][0], kind, docs[n][1])
            vals = {n: fn(d, rel) for n, (d, rel) in docs.items()}
            for key in vals[0]:
                xs = [vals[n].get(key) for n in (0, 1, 2)]
                if None in xs:
                    continue
                cfg, w, s, metric = key
                res["ranges"][f"{kind}|{p}|{cfg}|{w}|{s}|{metric}"] = {
                    "values": xs,
                    "range": max(xs) - min(xs),
                }
    # largest range per group (kind, metric), over products, configs, windows and sets
    groups: dict = {}
    for k, v in res["ranges"].items():
        kind, p, cfg, w, s, metric = k.split("|")
        g = f"{kind}|{metric}"
        if g not in groups or v["range"] > groups[g]["range"]:
            groups[g] = {"range": v["range"], "where": k}
        g2 = f"{kind}|{metric}|{w}"
        if g2 not in groups or v["range"] > groups[g2]["range"]:
            groups[g2] = {"range": v["range"], "where": k}
    res["max_range"] = groups
    for g, v in sorted(groups.items()):
        lines.append(f"{g:40s} max range {v['range']:.4f}  at {v['where']}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "seed_spread.json").write_text(json.dumps(res, indent=1))
    (args.out / "seed_spread.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
