"""paper_tables_v2 seed claims (App. D, Section 5.5, U1 and RQ3 seed sentences) and their guards, on synthetic data."""

from __future__ import annotations

from typing import TYPE_CHECKING

import paper_tables_v2 as P
import pytest
from rq1_paper_tables import ResultError

if TYPE_CHECKING:
    from pathlib import Path

PRODS = ("aef", "tessera", "olmo")


def _doc(
    falls: dict[str, list[float]],
    pix_drop: dict[int, float] | None = None,
    rise: list[float] | None = None,
) -> tuple[dict, dict]:
    """seed_spread 'ranges' and the RQ4 section's out dict for a base site AUROC of 0.95."""
    rng: dict = {}
    out: dict = {"rq4": {}}
    for p in PRODS:
        base = [0.95, 0.951, 0.949]
        wn = [b - f for b, f in zip(base, falls[p], strict=True)]

        def put(cfg: str, metric: str, xs: list[float], p: str = p) -> None:
            rng[f"rq4|{p}|{cfg}|2019-2021|field_sets|{metric}"] = {
                "values": xs,
                "range": max(xs) - min(xs),
            }

        put("base", "site_auroc", base)
        put("w_none", "site_auroc", wn)
        put("base", "pixel_auroc", [0.9, 0.9, 0.9])
        for px in (25, 100, 300):
            put(f"px{px}_s0", "pixel_auroc", [0.9 - (pix_drop or {}).get(px, 0.002)] * 3)
        for px, d in ((25, 0.001), (100, -0.002), (300, 0.0005)):
            put(f"px{px}_s0", "site_auroc", [b + d for b in base])
            out["rq4"]["site", p, "px", px, "2019-2021", "field_sets"] = [base[0] + d]
        out["rq4"]["site", p, "weighting", "b1-shares", "2019-2021", "field_sets"] = [base[0]]
        out["rq4"]["site", p, "weighting", "none", "2019-2021", "field_sets"] = [wn[0]]
    # App. D: TESSERA in 2023-2025, 25 px per polygon minus base model per seed
    late_base = [0.931, 0.9315, 0.929]
    late_px = [b + r for b, r in zip(late_base, rise or TESS_RISE, strict=True)]
    for cfg, xs in (("base", late_base), ("px25_s0", late_px)):
        rng[f"rq4|tessera|{cfg}|2023-2025|field_sets|site_auroc"] = {
            "values": xs,
            "range": max(xs) - min(xs),
        }
    out["rq4"]["site", "tessera", "weighting", "b1-shares", "2023-2025", "field_sets"] = [
        late_base[0]
    ]
    out["rq4"]["site", "tessera", "px", 25, "2023-2025", "field_sets"] = [late_px[0]]
    return rng, out


TESS_RISE = [0.0108, 0.0094, 0.0125]


FALLS = {
    "aef": [0.006, 0.011, 0.008],
    "tessera": [0.0066, 0.0072, 0.0066],
    "olmo": [0.0043, 0.0045, 0.0052],
}


def test_claims_hold() -> None:
    rng, out = _doc(FALLS)
    res = P._seed_rq4_claims(rng, out, "test")
    assert res["falls"]["aef"] == pytest.approx(FALLS["aef"])
    assert res["cap_max"] == pytest.approx(0.002)
    assert res["tess_px25_late_rise"] == pytest.approx(TESS_RISE)


def test_tessera_px25_late_must_rise_for_every_seed() -> None:
    rng, out = _doc(FALLS, rise=[0.0108, -0.0001, 0.0125])
    with pytest.raises(ResultError, match="does not raise TESSERA"):
        P._seed_rq4_claims(rng, out, "test")


def test_tessera_px25_late_seed0_must_equal_rq4_section() -> None:
    rng, out = _doc(FALLS)
    out["rq4"]["site", "tessera", "px", 25, "2023-2025", "field_sets"] = [0.5]
    with pytest.raises(ResultError, match="seed 0"):
        P._seed_rq4_claims(rng, out, "test")


def test_unweighted_must_fall_for_every_seed() -> None:
    rng, out = _doc({**FALLS, "olmo": [0.004, -0.001, 0.005]})
    with pytest.raises(ResultError, match="does not fall for every seed"):
        P._seed_rq4_claims(rng, out, "test")


def test_aef_must_vary_most() -> None:
    rng, out = _doc({**FALLS, "tessera": [0.001, 0.02, 0.007]})
    with pytest.raises(ResultError, match="varies most for another product"):
        P._seed_rq4_claims(rng, out, "test")


@pytest.mark.parametrize("px", [25, 100, 300])
def test_pixel_auroc_must_fall_with_every_cap(px: int) -> None:
    rng, out = _doc(FALLS, pix_drop={px: -0.001})
    with pytest.raises(ResultError, match=f"with {px} px"):
        P._seed_rq4_claims(rng, out, "test")


def test_seed0_must_equal_rq4_section() -> None:
    rng, out = _doc(FALLS)
    out["rq4"]["site", "aef", "weighting", "none", "2019-2021", "field_sets"] = [0.5]
    with pytest.raises(ResultError, match="is not the RQ4 value"):
        P._seed_rq4_claims(rng, out, "test")


# ---------------------------------------------------------------- Section 5.5 range sentence

GH_LAST = ("aef", "ghana", "2023-2025", "rubber")


def test_range_claims_hold() -> None:
    P._seed_range_claims(0.047, 0.109, ("olmo", "ghana", "2023-2025", "ghana"), 0.088, GH_LAST, "t")


@pytest.mark.parametrize(("fixed", "cls"), [(0.04, 0.088), (0.109, 0.047)])
def test_range_must_exceed_area_matched(fixed: float, cls: float) -> None:
    with pytest.raises(ResultError, match="does not exceed"):
        P._seed_range_claims(0.047, fixed, GH_LAST, cls, GH_LAST, "t")


@pytest.mark.parametrize(
    "where", [("aef", "civ", "2023-2025", "rubber"), ("aef", "ghana", "2019-2021", "rubber")]
)
def test_range_must_peak_for_ghana_only_last_window(where: tuple) -> None:
    with pytest.raises(ResultError, match="varies most"):
        P._seed_range_claims(0.047, 0.109, GH_LAST, 0.088, where, "t")


# ------------------------------------------------------------------ U1 seed sentence


def _u1_ivs(**over: list) -> dict:
    ivs = {
        ("aef", "field_sets"): [(0.06, 0.02, 0.12), (0.05, 0.01, 0.10), (0.06, 0.02, 0.12)],
        ("tessera", "field_sets"): [(0.006, -0.013, 0.026)] * 3,
        ("olmo", "field_sets"): [
            (0.024, -0.002, 0.048),
            (0.034, 0.006, 0.061),
            (0.03, 0.003, 0.05),
        ],
        ("aef", "coldci"): [(0.05, 0.04, 0.06)] * 3,
        ("tessera", "coldci"): [(0.013, 0.01, 0.015)] * 3,
        ("olmo", "coldci"): [(0.015, 0.01, 0.02)] * 3,
    }
    for k, v in over.items():
        p, s = k.split("__")
        ivs[p, s] = v
    return ivs


def test_u1_seed_claims_hold() -> None:
    P._u1_seed_claims(_u1_ivs(), "t")


@pytest.mark.parametrize(
    "over",
    [
        {"olmo__field_sets": [(0.03, 0.001, 0.05)] * 3},  # seed 0 no longer includes zero
        {"olmo__field_sets": [(0.02, -0.01, 0.05)] * 3},  # seeds 1, 2 no longer above zero
        {"tessera__field_sets": [(-0.03, -0.05, -0.01)] * 3},  # below zero, not 'includes'
        {"aef__field_sets": [(0.06, 0.02, 0.12), (0.04, -0.001, 0.1), (0.06, 0.02, 0.12)]},
        {"tessera__coldci": [(0.01, -0.001, 0.02)] * 3},
    ],
)
def test_u1_seed_claims_refuse(over: dict) -> None:
    with pytest.raises(ResultError):
        P._u1_seed_claims(_u1_ivs(**over), "t")


def test_u1_seed_claims_need_every_seed() -> None:
    ivs = _u1_ivs()
    ivs["olmo", "field_sets"] = ivs["olmo", "field_sets"][:1]
    with pytest.raises(ResultError, match="no paired intervals"):
        P._u1_seed_claims(ivs, "t")


# ------------------------------------------------------------- RQ3 COLD-CI seed sentence

COLDCI = {
    "aef": [(-0.0093, -0.0144, -0.0027), (-0.0080, -0.0126, -0.0013), (-0.0060, -0.0118, 0.0)],
    "tessera": [(-0.0009, -0.0042, 0.0012), (-0.0031, -0.0053, -0.0001), (-0.002, -0.0045, 0.0007)],
    "olmo": [(-0.002, -0.0058, 0.0002), (-0.0031, -0.0072, 0.0004), (-0.0026, -0.0059, 0.0005)],
}


def test_coldci_seed_claims_hi_near_zero() -> None:
    # largest |upper end| of TESSERA and OlmoEarth over seeds 0-2; AEF left out
    assert P._coldci_seed_claims(COLDCI, "t") == 0.0012


def test_coldci_seed_claims_aef_upper_end_free() -> None:
    far = {**COLDCI, "aef": [*COLDCI["aef"][:2], (-0.009, -0.02, -0.006)]}
    assert P._coldci_seed_claims(far, "t") == 0.0012


def test_coldci_seed_claims_upper_end_near_zero() -> None:
    bad = {**COLDCI, "olmo": [*COLDCI["olmo"][:2], (-0.008, -0.02, -0.006)]}
    with pytest.raises(ResultError, match="within"):
        P._coldci_seed_claims(bad, "t")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("d", [-0.0096, -0.011])  # -0.96 prints as -1
def test_coldci_every_seed_under_one_point(seed: int, d: float) -> None:
    ivs = list(COLDCI["aef"])
    ivs[seed] = (d, d - 0.004, min(d + 0.004, 0.0))
    with pytest.raises(ResultError, match="under 1 pp"):
        P._coldci_seed_claims({**COLDCI, "aef": ivs}, "t")


def test_coldci_no_interval_above_zero() -> None:
    bad = {**COLDCI, "tessera": [*COLDCI["tessera"][:2], (0.003, 0.001, 0.005)]}
    with pytest.raises(ResultError, match="above zero"):
        P._coldci_seed_claims(bad, "t")


# ----------------------------------------------------------------- G run site table


def test_g_site_table(tmp_path: Path) -> None:
    import pandas as pd

    ref = pd.DataFrame({"unit_id": ["a", "c"], "y": [1, 0], "cell": ["x", "y"]})
    g = pd.DataFrame(
        {
            "config_key": ["2019-2021_xgb"] * 3,
            "unit_id": ["c", "b", "a"],
            "y": [0, 1, 1],
            "cell": ["y", "z", "x"],
            "mean_prob": [0.1, 0.5, 0.9],
        }
    )
    f = tmp_path / "u.parquet"
    g.to_parquet(f)
    got = P._g_site_table(f, ref)
    assert got["unit_id"].tolist() == ["a", "c"]
    assert got["mean_prob"].tolist() == [0.9, 0.1]
    g.loc[0, "cell"] = "q"
    g.to_parquet(f)
    with pytest.raises(ResultError, match="differ"):
        P._g_site_table(f, ref)


# ------------------------------------------------------- percentage-point intervals (CD-W6)


@pytest.mark.parametrize(
    ("v", "want"),
    [
        ((0.036, 0.0076, 0.153), ("+3.6", "+0.8", "+15.3")),  # a bound under 1 pp: all one decimal
        ((-0.009, -0.014, -0.003), ("-0.9", "-1.4", "-0.3")),  # point under 1 pp
        ((0.28, 0.11, 0.41), ("+28", "+11", "+41")),  # all whole
        ((0.05, 0.0, 0.1), ("+5", "0", "+10")),  # an exact zero bound stays whole
    ],
)
def test_add_ci_pp_one_decimal_for_all_three(v: tuple, want: tuple) -> None:
    m = P.Macros()
    m.group("t", "rqT")
    m.add_ci("X", v, P.f_signed_pp)
    got = dict(m.groups[-1][1])
    assert tuple(got[f"rqTX{s}"] for s in ("", "Lo", "Hi")) == tuple(
        rf"\ensuremath{{{w}}}" for w in want
    )
