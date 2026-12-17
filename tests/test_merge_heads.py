"""scripts/merge_heads.py on synthetic sweep run folders."""

import json
from pathlib import Path

import merge_heads as mh
import pytest

FOLDS = [{"fold": k, "n_test": 100 + k, "pos_frac_test": 0.5 + k / 100} for k in range(5)]


def _entry(model: str, window: str = "2019-2021", folds: list | None = None) -> dict:
    return {"window": window, "model": model, "threshold": 0.4, "cv": {"per_fold": folds or FOLDS}}


def write_sweep(root: Path, models: list[str], **cfg_over: object) -> None:
    root.mkdir(parents=True)
    cfg = {
        "embedding": "aef",
        "n_dims": 64,
        "years": [2019, 2020, 2021],
        "windows": ["2019-2021"],
        "pooled": True,
        "seed": 0,
        "class_weight": "balanced",
        "region": "all",
        "models": models,
        "dataset_cache": f"/somewhere/{root.name}/bin_yrwindow_key123.npz",
        "holdout_cells_sha256": "abc",
        **cfg_over,
    }
    (root / "run_config.json").write_text(json.dumps(cfg))
    windows, pooled = {}, {}
    for m in models:
        sfx = "" if m == "lr" else f"_{m}"
        windows[f"2019-2021{sfx}"] = _entry(m)
        pooled[f"2019-2021_pooled{sfx}"] = _entry(m)
        for key in (f"2019-2021{sfx}", f"2019-2021_pooled{sfx}"):
            (root / f"model_{key}.joblib").write_bytes(b"model " + key.encode())
            (root / f"model_{key}.meta.json").write_text(json.dumps({"config_key": key}))
    (root / "metrics.json").write_text(
        json.dumps({"embedding": "aef", "windows": windows, "pooled": pooled, "coverage": {}})
    )


@pytest.fixture
def runs(tmp_path: Path) -> tuple[Path, Path]:
    write_sweep(tmp_path / "base", ["lr", "rf", "xgb"])
    write_sweep(tmp_path / "add", ["mlp"])
    return tmp_path / "base", tmp_path / "add"


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(root.iterdir())}


def test_merge(runs: tuple[Path, Path]) -> None:
    base, add = runs
    before = json.loads((base / "metrics.json").read_text())
    (base / "cost_log.json").write_text(
        json.dumps({"stages": [{"name": "fit:xgb", "wall_s": 2.0}]})
    )
    (add / "cost_log.json").write_text(
        json.dumps({"host": "h200", "stages": [{"name": "fit:mlp", "wall_s": 5.0, "counters": {}}]})
    )
    mh.main(["--base", str(base), "--add", str(add)])
    cfg = json.loads((base / "run_config.json").read_text())
    assert cfg["models"] == ["lr", "rf", "xgb", "mlp"]
    assert cfg["merged_heads"][0]["keys"] == ["2019-2021_mlp", "2019-2021_pooled_mlp"]
    m = json.loads((base / "metrics.json").read_text())
    assert list(m["windows"]) == ["2019-2021", "2019-2021_rf", "2019-2021_xgb", "2019-2021_mlp"]
    for block in ("windows", "pooled"):
        for k, v in before[block].items():
            assert m[block][k] == v  # non-MLP entries untouched
    assert m["coverage"] == {}
    assert (base / "model_2019-2021_pooled_mlp.joblib").read_bytes() == (
        add / "model_2019-2021_pooled_mlp.joblib"
    ).read_bytes()
    cost = json.loads((base / "cost_log.json").read_text())
    assert [s["name"] for s in cost["stages"]] == ["fit:xgb", "fit:mlp"]
    assert cost["stages"][1]["counters"]["merged_from"] == str(add)
    assert cost["totals"]["wall_s"] == 7.0
    assert len(list(base.glob("metrics.json.pre_merge_*"))) == 1
    # a second merge of the same head is refused
    with pytest.raises(mh.MergeError, match="already has the head"):
        mh.main(["--base", str(base), "--add", str(add)])


def test_dry_run_writes_nothing(runs: tuple[Path, Path]) -> None:
    base, add = runs
    snap = _snapshot(base)
    mh.main(["--base", str(base), "--add", str(add), "--dry-run"])
    assert _snapshot(base) == snap


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"seed": 1}, "seed differs"),
        ({"holdout_cells_sha256": "zzz"}, "holdout_cells_sha256 differs"),
        ({"dataset_cache": "/x/bin_yrwindow_other.npz"}, "dataset cache key differs"),
        ({"years": [2019, 2020]}, "years differs"),
    ],
)
def test_refuses_different_runs(tmp_path: Path, over: dict, match: str) -> None:
    write_sweep(tmp_path / "base", ["lr", "rf", "xgb"])
    write_sweep(tmp_path / "add", ["mlp"], **over)
    snap = _snapshot(tmp_path / "base")
    with pytest.raises(mh.MergeError, match=match):
        mh.main(["--base", str(tmp_path / "base"), "--add", str(tmp_path / "add")])
    assert _snapshot(tmp_path / "base") == snap


def test_refuses_different_folds(runs: tuple[Path, Path]) -> None:
    base, add = runs
    m = json.loads((add / "metrics.json").read_text())
    m["pooled"]["2019-2021_pooled_mlp"]["cv"]["per_fold"][2]["n_test"] = 999
    (add / "metrics.json").write_text(json.dumps(m))
    snap = _snapshot(base)
    with pytest.raises(mh.MergeError, match="CV folds differ"):
        mh.main(["--base", str(base), "--add", str(add)])
    assert _snapshot(base) == snap


def test_never_overwrites(runs: tuple[Path, Path]) -> None:
    base, add = runs
    (base / "model_2019-2021_mlp.joblib").write_bytes(b"stale")
    with pytest.raises(mh.MergeError, match="never overwritten"):
        mh.main(["--base", str(base), "--add", str(add)])
    assert (base / "model_2019-2021_mlp.joblib").read_bytes() == b"stale"
    # only the merged heads are taken from the added run, even if it holds others
    (base / "model_2019-2021_mlp.joblib").unlink()
    m = json.loads((add / "metrics.json").read_text())
    m["windows"]["2019-2021"] = _entry("lr") | {"threshold": 0.99}
    (add / "metrics.json").write_text(json.dumps(m))
    mh.main(["--base", str(base), "--add", str(add)])
    assert (
        json.loads((base / "metrics.json").read_text())["windows"]["2019-2021"]["threshold"] == 0.4
    )
