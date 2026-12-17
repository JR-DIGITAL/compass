"""scripts/u1_operating.py (O2U, t_op of the U1 configs) on synthetic data: config lookup,
the U1 OOF file reader with its recomputed t* check, the t-op JSON, the cache resolver and
the line-up refusal."""

import json
from pathlib import Path

import numpy as np
import pytest
import u1_operating as uo
import x2_transfer as xt


def _oof(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.6).astype(np.int8)
    p = np.clip(0.35 * y + rng.random(n) * 0.65, 0, 1).astype(np.float32)
    w = rng.uniform(0.5, 2.0, n)
    return p, y, w


def _save(tmp_path: Path, p, y, w, t_star: float, name: str = "update_25_s0_xgb.npz") -> Path:
    return xt.save_oof(tmp_path / name, p, y, w, np.array(["h3_a"] * len(y)),
                       np.zeros(len(y), np.int8), None, t_star)  # fmt: skip


def test_u1_config_lookup():
    doc = {
        "configs": {
            "update_25_s0:xgb": {"arm": "update", "cv": {"auroc_oof": 0.9}, "t_star": 0.4},
            "gh:xgb": {"arm": "gh", "cv": None, "t_star": 0.3},
        },
        "skipped_configs": {"update_1_s0": "no cells"},
    }
    assert uo.u1_config(doc, "update_25_s0")["t_star"] == 0.4
    with pytest.raises(SystemExit, match="not in u1_result"):
        uo.u1_config(doc, "update_5_s0")
    with pytest.raises(SystemExit, match="skipped"):
        uo.u1_config(doc, "update_1_s0")
    with pytest.raises(SystemExit, match="reference model"):
        uo.u1_config(doc, "gh")


def test_load_u1_oof_passes_and_reads_weights(tmp_path):
    p, y, w = _oof()
    t = xt.select_threshold_f1(p, y, w)
    path = _save(tmp_path, p, y, w, t)
    d = uo.load_u1_oof(path, [("meta", t)], n_rows=len(y))
    assert d["check"]["status"] == "passed"
    assert d["t_star"] == pytest.approx(t)
    np.testing.assert_array_equal(d["weight"], w)
    np.testing.assert_array_equal(d["y"], y)


def test_load_u1_oof_unweighted(tmp_path):
    p, y, _ = _oof()
    t = xt.select_threshold_f1(p, y, None)
    d = uo.load_u1_oof(_save(tmp_path, p, y, None, t), [])
    assert d["weight"] is None


@pytest.mark.parametrize("where", ["file", "ref"])
def test_load_u1_oof_refuses_other_t_star(tmp_path, where):
    p, y, w = _oof()
    t = xt.select_threshold_f1(p, y, w)
    t_file = t + 0.01 if where == "file" else t
    ref = [("u1_result", t + 0.01 if where == "ref" else t)]
    with pytest.raises(SystemExit, match="t\\* check refused"):
        uo.load_u1_oof(_save(tmp_path, p, y, w, t_file), ref)


def test_load_u1_oof_refuses_row_count_and_other_format(tmp_path):
    p, y, w = _oof()
    t = xt.select_threshold_f1(p, y, w)
    path = _save(tmp_path, p, y, w, t)
    with pytest.raises(SystemExit, match="rows, the config has"):
        uo.load_u1_oof(path, [], n_rows=len(y) + 1)
    other = tmp_path / "oof_rerun.npz"  # operating_threshold.load_oof's format
    np.savez(other, oof=p, y=y, weight=w, meta_json=json.dumps({}))
    with pytest.raises(SystemExit, match="not a U1 OOF file"):
        uo.load_u1_oof(other, [])


def test_t_op_doc_shape(tmp_path):
    p, y, w = _oof()
    t = xt.select_threshold_f1(p, y, w)
    path = _save(tmp_path, p, y, w, t)
    d = uo.load_u1_oof(path, [])
    mm = tmp_path / "model_update_25_s0_xgb.meta.json"
    mm.write_text("{}")
    doc = uo.t_op_doc("olmo", "update_25_s0", path, d, 0.231, tmp_path / "pi.json", {}, mm, None)
    for k in ("t_op", "sensitivity", "own_t_star", "curve", "oof_t_star_check", "config_key"):
        assert k in doc
    assert set(doc["sensitivity"]) == {"youden_j", "oof_recall_90", "oof_recall_95"}
    thr = uo.ot.thresholds_of(doc)
    assert thr["t_op"] == doc["t_op"]["threshold"]
    assert abs(round(thr["t_op"] * 100) - thr["t_op"] * 100) < 1e-9  # on the map grid
    assert doc["own_t_star"]["threshold"] == pytest.approx(t)


def test_resolve_cache(tmp_path, monkeypatch):
    name = "bin_cache.npz"
    (tmp_path / "olmo").mkdir()
    (tmp_path / "olmo" / name).write_bytes(b"x")
    monkeypatch.setattr(uo, "REBUILD", tmp_path)
    got = uo.resolve_cache(f"/elsewhere/rebuild_v4/olmo/{name}", "olmo", None)
    assert got == tmp_path / "olmo" / name
    other = tmp_path / "other.npz"
    other.write_bytes(b"x")
    with pytest.raises(SystemExit, match="is not the U1 cache"):
        uo.resolve_cache(f"/elsewhere/{name}", "olmo", other)
    with pytest.raises(SystemExit, match="not found"):
        uo.resolve_cache("/elsewhere/missing.npz", "olmo", None)


def _summary(recall: float, fpr: float, fp: str = "abc") -> dict:
    pt = {"point": {"recall": recall, "fpr": fpr}}
    return {
        "primary_level": "unit_primary",
        "bootstrap": {"fingerprint": fp},
        "operating_points": {"own_t_star": {"unit_primary": pt}},
    }


def test_line_up_refusals():
    ref_sets = {"field_sets": {"summary": _summary(0.9, 0.2)}}
    thr = {"own_t_star": 0.33}
    uo.line_up(_summary(0.9, 0.2), ref_sets, "field_sets", thr, thr, "x")  # passes
    with pytest.raises(SystemExit, match="not in u1_result"):
        uo.line_up(_summary(0.9, 0.2), ref_sets, "coldci", thr, thr, "x")
    with pytest.raises(SystemExit, match="own t\\*"):
        uo.line_up(_summary(0.9, 0.2), ref_sets, "field_sets", {"own_t_star": 0.34}, thr, "x")
    with pytest.raises(SystemExit, match="fingerprint"):
        uo.line_up(_summary(0.9, 0.2, fp="zzz"), ref_sets, "field_sets", thr, thr, "x")
    with pytest.raises(SystemExit, match="recall"):
        uo.line_up(_summary(0.91, 0.2), ref_sets, "field_sets", thr, thr, "x")
    with pytest.raises(SystemExit, match="fpr"):
        uo.line_up(_summary(0.9, 0.21), ref_sets, "field_sets", thr, thr, "x")
