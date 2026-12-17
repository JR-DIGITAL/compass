"""pooled_years_section and pooled_years_table of scripts/paper_tables_v2.py, and the
supplement figure (scripts/pooled_years_fig.py), on synthetic outputs of
scripts/supplement/pooled_years_sites.py and pooled_years_obs_flicker.py."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import paper_tables_v2 as v2
import pooled_years_fig
import pytest
import rasterio
import rq1_paper_tables as rpt
from rasterio.transform import from_bounds

YEARS = (2019, 2020, 2021)
DET = {
    "aef": (0.963, 0.973, 0.981),
    "tessera": (0.956, 0.975, 0.972),
    "olmo": (0.965, 0.981, 0.963),
}
FPR = {
    "aef": (0.285, 0.215, 0.276),
    "tessera": (0.220, 0.224, 0.256),
    "olmo": (0.154, 0.147, 0.182),
}
T_MA = {"aef": (0.49, 0.51, 0.49), "tessera": (0.44, 0.46, 0.46), "olmo": (0.49, 0.44, 0.57)}
FLIP_NC = {"aef": 0.2365, "tessera": 0.2547, "olmo": 0.15498}
SMALL = {"aef": (0.226, 0.247), "tessera": (0.199, 0.262), "olmo": (0.226, 0.194)}  # cocoa, non
LARGE = {"aef": (0.043, 0.102), "tessera": (0.018, 0.094), "olmo": (0.023, 0.079)}
RHO = {"aef": 0.186, "tessera": 0.218, "olmo": 0.0004}
STACKED = {"aef": (0.991, 0.277), "tessera": (0.988, 0.240), "olmo": (0.992, 0.175)}
N = {"aef": (3497, 1226), "tessera": (3498, 1221), "olmo": (3500, 1226)}
BOUNDS = [-1.40, 5.78, -1.39, 5.79]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _ci(x: float) -> list[float]:
    return [x - 0.02, x + 0.01]


def _block(gh: Path, name: str, det: float, fpr: float, t: float, p: str, share: float) -> dict:
    f = gh / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"name": name}))
    return {
        "t_matched": t,
        "target_share": share,
        "target_reference": "concat xgb model, window 2019-2021, own t*, AOI sample",
        "det": det,
        "det_ci95": _ci(det),
        "fpr": fpr,
        "fpr_ci95": _ci(fpr),
        "n_cocoa": N[p][0],
        "n_non_cocoa": N[p][1],
        "result_json": str(f),
        "result_json_sha256": _sha(f),
    }


def _share(x: float, n: int) -> dict:
    return {"share": x, "n": n, "n_changed": round(x * n)}


def write_pooled(root: Path) -> None:
    """GH result files and the two JSONs of POOLED_years, as the scripts write them."""
    out = root / "POOLED_years"
    out.mkdir(parents=True)
    prods, unit_tables = {}, {}
    for p in v2.MAIN3:
        gh = root / "h200_gh" / "results" / f"GH_{p}"
        share = {"aef": 0.3294, "tessera": 0.3228, "olmo": 0.31}[p]
        years = {
            str(y): _block(gh, f"2019-2021_pooled_xgb/pooled_{y}.json", DET[p][i], FPR[p][i],
                           T_MA[p][i], p, share)
            for i, y in enumerate(YEARS)
        }  # fmt: skip
        stacked = _block(gh, "2019-2021_xgb/window_2019-2021.json", *STACKED[p], 0.36, p, share)
        n_c, n_nc = N[p]
        sizes = {
            b: {
                "cocoa": _share(c, 900),
                "non_cocoa": _share(nc, 2000),
                "all": _share((900 * c + 2000 * nc) / 2900, 2900),
            }
            for b, (c, nc) in (("1-4 px", SMALL[p]), ("5-20", (0.1, 0.2)),
                               ("21-100", (0.08, 0.17)), (">100", LARGE[p]))
        }  # fmt: skip
        prods[p] = {
            "years": years,
            "stacked": {"2019-2021": stacked},
            "flip_2019_2021": {
                "field": {"cocoa": _share(0.05, n_c), "non_cocoa": _share(FLIP_NC[p], n_nc)},
                "COLD-CI": {"cocoa": _share(0.087, 11777), "non_cocoa": _share(0.14, 5963)},
                "map-derived": {"cocoa": _share(0.0, 0), "non_cocoa": _share(0.19, 4609)},
            },
            "flip_2019_2021_by_size": sizes,
        }
        t = gh / "units_2019-2021_pooled_xgb_pooled_2019.parquet"
        t.write_bytes(b"units " + p.encode())
        unit_tables[str(t)] = _sha(t)
    sites = {
        "gh_results": {p: str(root / "h200_gh" / "results" / f"GH_{p}") for p in v2.MAIN3},
        "products": prods,
        "inputs": unit_tables,
    }
    pairs = {
        p: {"pairs": {"2021-2022": {"rho_absdprob_absds1": RHO[p]}}, "n_sites": 10700}
        for p in v2.MAIN3
    }
    obs = {"products": pairs, "inputs": unit_tables}
    (out / v2.POOLED_SITES_JSON).write_text(json.dumps(sites))
    (out / v2.POOLED_OBS_JSON).write_text(json.dumps(obs))


def write_sources(root: Path, pooled: object = "default", **extra: object) -> Path:
    cfg = {
        "version": 2,
        "root": str(root),
        "maps_root": str(root / "maps"),
        "drop_classes": ["galamsey"],
        "reference_share": 0.3164,
        "heads": {p: f"h200_gh/results/GH_{p}" for p in v2.MAIN3},
        "pooled_years": {"results": "POOLED_years"} if pooled == "default" else pooled,
        **extra,
    }
    path = root / "sources.yaml"
    path.write_text(json.dumps(cfg))  # JSON is valid YAML
    return path


def run(root: Path, out: dict | None = None, figures: Path | None = None) -> tuple:
    src = v2.Sources(write_sources(root), None, None)
    m, out = v2.Macros(), (out if out is not None else {"files": {}, "figures": {}})
    v2.pooled_years_section(m, src, out, figures or root / "figures_v2")
    return _vals(m), out


def _vals(m: v2.Macros) -> dict[str, str]:
    return {n: v for _, items in m.groups for n, v in items}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "results"
    write_pooled(r)
    return r


def test_pooled_macros(root: Path) -> None:
    vals, _ = run(root)
    assert vals["rqPooledAefFieldYearNineteenDetMa"] == r"96\%"
    assert vals["rqPooledAefFieldYearNineteenDetMaLo"] == r"94\%"
    assert vals["rqPooledTessFieldYearTwentyOneFprMa"] == r"26\%"
    assert vals["rqPooledOlmoFieldYearTwentyFprMaHi"] == r"16\%"
    assert vals["rqPooledOlmoYearTwentyOneTMa"] == "0.57"
    assert vals["rqPooledFieldDetMaMin"] == r"96\%"
    assert vals["rqPooledFieldDetMaMax"] == r"98\%"
    # whole percent of the exact share, not of a value rounded to three decimals first
    assert vals["rqPooledTessFlipFieldNonCocoa"] == r"25\%"
    assert vals["rqPooledOlmoFlipFieldNonCocoa"] == r"15\%"
    assert vals["rqPooledFlipFieldNonCocoaMin"] == r"15\%"
    assert vals["rqPooledFlipFieldNonCocoaMax"] == r"25\%"
    assert vals["rqPooledAefFlipColdciNonCocoa"] == r"14\%"
    # size: per product both classes together; the range over products and the two classes
    assert vals["rqPooledAefFlipSizeOneFour"] == r"24\%"
    assert vals["rqPooledFlipSizeOneFourMin"] == r"19\%"
    assert vals["rqPooledFlipSizeOneFourMax"] == r"26\%"
    assert vals["rqPooledFlipSizeOverHundredMin"] == r"2\%"
    assert vals["rqPooledFlipSizeOverHundredMax"] == r"10\%"
    assert vals["rqPooledAefRhoSOneTwentyOneTwentyTwo"] == "0.19"
    assert vals["rqPooledOlmoRhoSOneTwentyOneTwentyTwo"] == "0.00"  # no "-0.00" either
    assert not any(k.startswith("rqPooled") and "WinNineteen" in k for k in vals)


def test_pooled_table(root: Path) -> None:
    _, out = run(root)
    table = v2.pooled_years_table(out, "% header")
    row = next(line for line in table.splitlines() if line.startswith("TESSERA & "))
    assert row.startswith(
        "TESSERA & " + v2.stack("99", "[97, 100]") + " & " + v2.stack("96", "[94, 97]")
    )
    assert row.endswith(r" & 5 & 25 \\")
    assert "Product & Stacked & 2019 & 2020 & 2021 & Stacked & 2019" in table
    assert "TESSERA 3,498 cocoa and 1,221 non-cocoa sites" in table
    assert r"\label{tab:v2-pooled-years}" in table
    for term in ("pooled-year model", "field sets", "area-matched threshold", "own target share"):
        assert term in table
    assert "\u2014" not in table
    assert "---" not in table


def test_pooled_not_available(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    src = v2.Sources(write_sources(root, pooled=None), None, None)
    m, out = v2.Macros(), {"files": {}, "figures": {}}
    v2.pooled_years_section(m, src, out, tmp_path / "figures_v2")
    vals = _vals(m)
    assert vals["rqPooledAefFieldYearNineteenDetMa"] == v2.NA
    assert vals["rqPooledFlipSizeOneFourMax"] == v2.NA
    assert all(not m.src_of[n] for n in m.names)
    assert "AEF & n/a" in v2.pooled_years_table(out, "%")
    assert not out["figures"]


def _edit(root: Path, name: str, fn) -> None:
    f = root / "POOLED_years" / name
    doc = json.loads(f.read_text())
    fn(doc)
    f.write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("gh_file", "changed since"),
        ("share", "target shares differ"),
        ("gh_dir", "not the configured heads"),
        ("flip_n", "flip sites differ"),
        ("obs_input", "differs from the file"),
        ("obs_none", "reads none of the unit tables"),
        ("rho", "rho_absdprob_absds1"),
    ],
)
def test_pooled_refuses(root: Path, change: str, match: str) -> None:
    gh = root / "h200_gh" / "results" / "GH_tessera"
    if change == "gh_file":
        (gh / "2019-2021_pooled_xgb" / "pooled_2020.json").write_text("{}")
    elif change == "share":
        _edit(root, v2.POOLED_SITES_JSON,
              lambda d: d["products"]["olmo"]["years"]["2021"].update(target_share=0.3164))  # fmt: skip
    elif change == "gh_dir":
        _edit(root, v2.POOLED_SITES_JSON, lambda d: d["gh_results"].update(aef="/x/GS_aef"))
    elif change == "flip_n":
        _edit(root, v2.POOLED_SITES_JSON,
              lambda d: d["products"]["aef"]["flip_2019_2021"]["field"]["cocoa"].update(n=10))  # fmt: skip
    elif change == "obs_input":
        _edit(root, v2.POOLED_OBS_JSON,
              lambda d: d["inputs"].update(dict.fromkeys(list(d["inputs"])[:1], "0" * 64)))  # fmt: skip
    elif change == "obs_none":
        _edit(root, v2.POOLED_OBS_JSON, lambda d: d.update(inputs={"/x/other.parquet": "0"}))
    elif change == "rho":
        _edit(root, v2.POOLED_OBS_JSON, lambda d: d["products"]["olmo"]["pairs"].clear())
    with pytest.raises(rpt.ResultError, match=match):
        run(root)


def test_pooled_stacked_equals_o2(root: Path) -> None:
    rows = {}
    for p in v2.MAIN3:
        for metric, v in zip(("recall", "fpr"), STACKED[p], strict=True):
            rows[p, "2019-2021", "field_sets", "matched_area", metric] = (v, v - 0.02, v + 0.01)
    run(root, {"files": {}, "figures": {}, "o2": {"rows": rows}})  # equal: passes
    rows["olmo", "2019-2021", "field_sets", "matched_area", "fpr"] = (0.18, 0.1, 0.3)
    with pytest.raises(rpt.ResultError, match="stacked field fpr"):
        run(root, {"files": {}, "figures": {}, "o2": {"rows": rows}})


# ---------------------------------------------------------------- figure


ZOOM = 15


def _tiles(d: Path, b: list[float]) -> None:
    from PIL import Image

    n = 2**ZOOM
    tx = [int((lon + 180) / 360 * n) for lon in (b[0], b[2])]
    ty = [
        int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n) for lat in (b[3], b[1])
    ]
    d.mkdir(parents=True)
    for x in range(tx[0], tx[1] + 1):
        for y in range(ty[0], ty[1] + 1):
            Image.new("RGB", (256, 256), (40, 90, 40)).save(d / f"{ZOOM}_{x}_{y}.jpg")


def _map(d: Path, tile: str, value: int, man: dict) -> None:
    d.mkdir(parents=True)
    arr = np.full((300, 300), value, np.uint8)
    arr[:20] = 255  # a nodata strip
    arr[150:, :] = 10
    tr = from_bounds(
        BOUNDS[0] - 0.01, BOUNDS[1] - 0.01, BOUNDS[2] + 0.01, BOUNDS[3] + 0.01, 300, 300
    )
    with rasterio.open(
        d / f"prob_{tile}.tif", "w", driver="GTiff", height=300, width=300, count=1,
        dtype="uint8", crs="EPSG:4326", transform=tr, nodata=255,
    ) as dst:  # fmt: skip
        dst.write(arr, 1)
    (d / "manifest.json").write_text(json.dumps(man))


def write_fig_inputs(root: Path) -> dict:
    maps = root / "maps"
    spec = {}
    for p in v2.MAIN3:
        emb = {} if p == "aef" else {"embedding": p}
        st = f"{p}_gh/window_2019-2021" if p != "aef" else "pooled/aef/window_2019-2021"
        _map(maps / st, "30NXM", 70, emb | {
            "config_key": "2019-2021_xgb", "input": "window_2019-2021", "t_matched": 0.36,
            "thresholds_from": f"data/results/h200_gh/results/GH_{p}/2019-2021_xgb/window_2019-2021.json",
        })  # fmt: skip
        for i, y in enumerate(YEARS):
            _map(maps / f"pooled/{p}/year_{y}", "30NXM", 60 + i, emb | {
                "config_key": "2019-2021_pooled_xgb", "input": f"pooled_{y}",
                "t_matched": T_MA[p][i],
                "thresholds_from": f"x/GH_{p}/2019-2021_pooled_xgb/pooled_{y}.json",
            })  # fmt: skip
        spec[p] = {"stacked": st, "years": f"pooled/{p}"}
    sites = root / "E7" / "sites.json"
    sites.parent.mkdir(parents=True)
    sites.write_text(json.dumps({"sites": [{"name": "rubber", "tile": "30NXM", "bounds": BOUNDS}]}))
    _tiles(root / "E7" / "basemap_tiles", BOUNDS)
    return {
        "window": "rubber",
        "sites": "E7/sites.json",
        "basemap_tiles": "E7/basemap_tiles",
        "maps": spec,
    }


def _fig_run(root: Path, fig: dict, monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.setattr(pooled_years_fig, "load_overlays", lambda b: {})
    jobs = {"maps": {"jobs": {"aef": None, "tessera": "tessera_gh", "olmo": "olmo_gh"}}}
    src = v2.Sources(
        write_sources(root, pooled={"results": "POOLED_years", "figure": fig}, **jobs), None, None
    )
    m, out = v2.Macros(), {"files": {}, "figures": {}}
    v2.pooled_years_section(m, src, out, root / "figures_v2")
    return out


def test_pooled_figure(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _fig_run(root, write_fig_inputs(root), monkeypatch)
    srcs, dest, sha = out["figures"]["figures_v2/pooled_years_zoom.pdf"]
    assert dest.is_file()
    assert sha == _sha(dest)
    assert "scripts/pooled_years_fig.py" in srcs
    assert any(s.endswith("pooled/olmo/year_2021") for s in srcs)
    # deterministic: the same inputs give the same file (no creation date in the PDF)
    out2 = _fig_run(root, _fig_spec_again(root), monkeypatch)
    assert out2["figures"]["figures_v2/pooled_years_zoom.pdf"][2] == sha


def _fig_spec_again(root: Path) -> dict:
    return {
        "window": "rubber",
        "sites": "E7/sites.json",
        "basemap_tiles": "E7/basemap_tiles",
        "maps": {
            p: {
                "stacked": f"{p}_gh/window_2019-2021"
                if p != "aef"
                else "pooled/aef/window_2019-2021",
                "years": f"pooled/{p}",
            }
            for p in v2.MAIN3
        },
    }


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda m: m.update(t_matched=0.5), "t_matched"),
        (lambda m: m.update(input="pooled_2022"), "map of"),
        (lambda m: m.update(embedding="aef"), "map, not olmo"),
        (lambda m: m.update(thresholds_from="x/GH_aef/2019-2021_pooled_xgb/pooled_2020.json"),
         "thresholds from"),
    ],
)  # fmt: skip
def test_pooled_figure_refuses(root: Path, monkeypatch: pytest.MonkeyPatch, edit, match) -> None:
    fig = write_fig_inputs(root)
    f = root / "maps" / "pooled" / "olmo" / "year_2020" / "manifest.json"
    man = json.loads(f.read_text())
    edit(man)
    f.write_text(json.dumps(man))
    with pytest.raises(rpt.ResultError, match=match):
        _fig_run(root, fig, monkeypatch)


def test_pooled_figure_stacked_must_be_paper_map(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = write_fig_inputs(root)
    fig["maps"]["tessera"]["stacked"] = "pooled/aef/window_2019-2021"
    with pytest.raises(rpt.ResultError, match="is not the job tessera_gh"):
        _fig_run(root, fig, monkeypatch)


def test_pooled_figure_needs_cached_tiles(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fig = write_fig_inputs(root)
    (root / "E8" / "basemap_tiles").mkdir(parents=True)  # an empty tile cache
    fig["basemap_tiles"] = "E8/basemap_tiles"
    with pytest.raises(SystemExit, match="not in the cache"):
        _fig_run(root, fig, monkeypatch)
