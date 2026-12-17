"""CSSVD rows per dataset scheme (C2 review item 6): consumers of a cache load the CSSVD
rows that cache was built from. Synthetic data only."""

from __future__ import annotations

import json

import compass_common as cc
import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box


@pytest.mark.parametrize(
    ("scheme", "dedupe"), [(None, False), ("v3", False), ("v4", True), ("v5", True)]
)
def test_cssvd_dedupe_for_scheme(scheme, dedupe):
    assert cc.cssvd_dedupe_for_scheme(scheme) is dedupe


def test_dataset_scheme_of():
    assert cc.dataset_scheme_of() is None
    assert cc.dataset_scheme_of(run_config={"years": [2019]}) is None
    assert cc.dataset_scheme_of(run_config={"dataset_scheme": "v4"}) == "v4"
    info = {"build_config": {"dataset_scheme": "v4"}}
    assert cc.dataset_scheme_of({"build_info_json": np.array(json.dumps(info))}) == "v4"
    assert cc.dataset_scheme_of({"build_info_json": np.array(json.dumps({}))}) is None
    assert cc.dataset_scheme_of({"units": np.array([])}) is None


def _cssvd_rows(dedupe: bool) -> gpd.GeoDataFrame:
    # rows 1 (repeated coordinate) and 2 (species_confirmed == 0) are dropped by dedupe
    idx = [0, 3] if dedupe else [0, 1, 2, 3]
    pts = {0: (-5.0, 6.0), 1: (-5.0, 6.0), 2: (-5.1, 6.1), 3: (-5.2, 6.2)}
    return gpd.GeoDataFrame(index=idx, geometry=[Point(*pts[i]) for i in idx], crs="EPSG:4326")


def test_x5_training_centroids_finds_v3_cssvd_units(monkeypatch):
    """A v3 cache holds units of CSSVD rows the v4 default drops; x5 must still place them."""
    import x5_distance as x5

    calls = []

    def fake_load_cssvd(log_note: str = "", dedupe: bool = True) -> gpd.GeoDataFrame:
        calls.append(dedupe)
        return _cssvd_rows(dedupe)

    coldci = gpd.GeoDataFrame(
        {"coldci_fid": [7]}, geometry=[box(-5.01, 6.0, -5.0, 6.01)], crs="EPSG:4326"
    )
    farms = gpd.GeoDataFrame(
        {"OBJECT_ID": [11]}, geometry=[box(-1.01, 6.0, -1.0, 6.01)], crs="EPSG:4326"
    )
    pts = gpd.GeoDataFrame({"OBJECT_ID": [21]}, geometry=[Point(-1.2, 6.2)], crs="EPSG:4326")
    monkeypatch.setattr(cc, "load_cssvd", fake_load_cssvd)
    monkeypatch.setattr(cc, "load_coldci", lambda: coldci.copy())
    monkeypatch.setattr(
        x5.gpd, "read_file", lambda path, layer=None: farms if layer == "cocoa_farms" else pts
    )
    units = np.array(["cssvd:1", "cssvd:2", "cssvd:0", "coldci:7", "ghana_farm:11"], dtype=object)
    sources = np.array(["cssvd", "cssvd", "cssvd", "coldci", "ghana_farm"], dtype=object)
    uniq, _, lonlat = x5.training_centroids(units, sources)
    assert calls == [False]
    assert not np.isnan(lonlat).any()
    got = dict(zip(uniq.tolist(), lonlat.tolist(), strict=True))
    assert got["cssvd:2"] == pytest.approx([-5.1, 6.1])
