"""paper_tables_v2 guards for the claims of Appendix A (RQ1) and the weighting-rule macros, on synthetic data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import paper_tables_v2 as P
import pytest
from rq1_paper_tables import ResultError


def _vals(**over: str) -> dict[str, str]:
    """Macro values for which every Appendix A claim holds; keyword overrides by short key."""
    rob = "rqOneRobust{}FieldWinNineteenTwentyOne{}"
    v = {
        rob.format("AefMinusOlmo", "SameSign"): "6",
        rob.format("AefMinusOlmo", "NVariants"): "6",
        rob.format("AefMinusTess", "NSig"): "0",
        rob.format("AefMinusOlmo", "DistZeroHalfLo"): r"\ensuremath{-0.024}",
        rob.format("AefMinusOlmo", "DistZeroHalfHi"): r"\ensuremath{+0.010}",
        "rqOneHeadsTessRuleTie": "yes",
        "rqOneHeadsTessRuleFirst": "XGBoost",
        "rqOneHeadsTessRuleXgbPredictCpu": "263",
        "rqOneHeadsTessRuleLrPredictCpu": "272",
        "rqOneHeadsOlmoRuleTie": "yes",
        "rqOneHeadsOlmoRuleFirst": "logistic regression",
        "rqOneHeadsOlmoRuleXgbPredictCpu": "332",
        "rqOneHeadsOlmoRuleLrPredictCpu": "335",
        "rqRefAefLrOwnMinusLrSiteFieldWinNineteenTwentyOne": r"\ensuremath{+0.001}",
        "rqRefTessLrOwnMinusLrSiteFieldWinNineteenTwentyOne": r"\ensuremath{0.000}",
        "rqRefOlmoLrOwnMinusLrSiteFieldWinNineteenTwentyOne": r"\ensuremath{0.000}",
    }
    v.update(over)
    return v


def test_appendix_a_guards_pass() -> None:
    P.appendix_a_guards(_vals())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rqOneRobustAefMinusOlmoFieldWinNineteenTwentyOneSameSign", "5"),
        ("rqOneRobustAefMinusTessFieldWinNineteenTwentyOneNSig", "1"),
        ("rqOneRobustAefMinusOlmoFieldWinNineteenTwentyOneDistZeroHalfHi", r"\ensuremath{-0.001}"),
        ("rqOneHeadsTessRuleTie", "no"),
        ("rqOneHeadsOlmoRuleFirst", "XGBoost"),
        ("rqOneHeadsOlmoRuleXgbPredictCpu", "340"),
        ("rqRefOlmoLrOwnMinusLrSiteFieldWinNineteenTwentyOne", r"\ensuremath{-0.002}"),
    ],
)
def test_appendix_a_guards_refuse(key: str, value: str) -> None:
    with pytest.raises(ResultError):
        P.appendix_a_guards(_vals(**{key: value}))


def test_appendix_a_guards_silent_when_not_available() -> None:
    P.appendix_a_guards(_vals(rqOneRobustAefMinusTessFieldWinNineteenTwentyOneNSig=P.NA))


def _r5(**over: tuple[float, float, float]) -> dict:
    gaps = {"aef": 0.06, "tessera": 0.03, "olmo": 0.01}
    r5 = {(p, s): (g, g / 2, g * 2) for p, g in gaps.items() for s, _ in P.SETS}
    for k, v in over.items():
        p, s = k.split("__")
        r5[p, s] = v
    return r5


def test_r5_claim_guard() -> None:
    P.r5_claim_guard(_r5())
    P.r5_claim_guard({})  # products not available: silent
    with pytest.raises(ResultError):
        P.r5_claim_guard(_r5(olmo__coldci=(0.04, 0.02, 0.06)))  # OlmoEarth no longer smallest
    with pytest.raises(ResultError):
        P.r5_claim_guard(_r5(tessera__field_sets=(0.03, -0.001, 0.06)))  # interval reaches zero


class _Src:
    """The Sources interface weighting_rule_section uses."""

    def __init__(self, entry: dict | None) -> None:
        self.cfg = {"weighting_rule": entry}
        self.src = "sources.yaml"
        self.used: dict = {}

    def path_for(self, kind: str, rel: str, product: str | None = None, file: bool = False) -> Path:
        return Path(rel)


def _ablation(tmp_path: Path, lo: float, weighting: str = "b1-shares") -> dict:
    blk = {
        "same_composition": True,
        "delta": {"threshold_free": {"unit_mean": {"auroc": {"point": 0.02, "ci95": [lo, 0.03]}}}},
    }
    doc = {
        "training_window": [2019, 2020, 2021],
        "configs": {
            "base:xgb": {"head": "xgb"},
            "w_b1shares:xgb": {
                "head": "xgb",
                "weighting": weighting,
                "windows": {"2019-2021": {"sets": {"ghana": {"delta_vs_base": blk}}}},
            },
        },
    }
    f = tmp_path / "ablation_result.json"
    f.write_text(json.dumps(doc))
    return {"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


def test_weighting_rule_section(tmp_path: Path) -> None:
    m = P.Macros()
    P.weighting_rule_section(m, _Src(_ablation(tmp_path, 0.004)))
    vals = {n: v for _, items in m.groups for n, v in items}
    assert vals["rqSetupWeightRuleAefSiteGhanaDelta"] == r"\ensuremath{+0.020}"
    assert vals["rqSetupWeightRuleAefSiteGhanaDeltaLo"] == r"\ensuremath{+0.004}"
    P.weighting_rule_section(P.Macros(), _Src(None))  # absent: no macros, no error


@pytest.mark.parametrize(("lo", "weighting"), [(-0.02, "b1-shares"), (0.004, "none")])
def test_weighting_rule_section_refuses(tmp_path: Path, lo: float, weighting: str) -> None:
    with pytest.raises(ResultError):
        P.weighting_rule_section(P.Macros(), _Src(_ablation(tmp_path, lo, weighting)))


def test_weighting_rule_section_refuses_changed_file(tmp_path: Path) -> None:
    entry = _ablation(tmp_path, 0.004)
    entry["sha256"] = "0" * 64
    with pytest.raises(ResultError):
        P.weighting_rule_section(P.Macros(), _Src(entry))
