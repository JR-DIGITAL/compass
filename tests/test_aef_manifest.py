import aef_manifest as am
import numpy as np
import rasterio
from rasterio.transform import from_origin


def _write(path, origin_x=-9.0, pix=8.9823e-5, w=16, h=16, count=64) -> str:
    prof = {
        "driver": "GTiff",
        "dtype": "int8",
        "count": count,
        "width": w,
        "height": h,
        "crs": "EPSG:4326",
        "transform": from_origin(origin_x, 7.2374, pix, pix),
        "compress": "zstd",
        "tiled": True,
        "blockxsize": 16,
        "blockysize": 16,
    }
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(np.zeros((count, h, w), dtype="int8"))
        dst.update_tags(TIFFTAG_SOFTWARE="test")
    return path


def _tile(tmp_path, shift=0.0) -> dict:
    files = {
        2019: _write(tmp_path / "a_2019.tif"),
        2020: _write(tmp_path / "a_2020.tif", origin_x=-9.0 + shift),
    }
    return am.build_manifest(["T"], [2019, 2020], lambda t, y: files.get(y), workers=2)


def test_consistent_pair_passes(tmp_path):
    m = _tile(tmp_path)
    assert m["summary"]["mismatches"] == []
    assert m["summary"]["sources"] == ["aef-mosaic-deltabit"]
    r = m["files"][0]
    assert r["tiff_software"] == "test"
    assert r["compression"] == "ZSTD"
    assert len(r["fingerprint_blake2b"]) == 64
    assert r["sha256"] is None
    assert m["manifest_hash"] == am.manifest_hash(m["files"])


def test_changed_transform_fails(tmp_path):
    m = _tile(tmp_path, shift=1e-4)
    assert any("transform" in x for x in m["summary"]["mismatches"])


def test_missing_year_and_unknown_source(tmp_path):
    f = {2019: _write(tmp_path / "b.tif", pix=2e-4)}
    m = am.build_manifest(["T"], [2019, 2020], lambda t, y: f.get(y), workers=1)
    assert m["files"][0]["source"] == "unknown"
    assert any("missing" in x for x in m["summary"]["mismatches"])


def test_sha256_option(tmp_path):
    p = _write(tmp_path / "c.tif")
    assert len(am.file_record("T", 2019, p, with_sha256=True)["sha256"]) == 64
