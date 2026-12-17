"""Summary of the CAPRESSA cocoa plot outlines that enter only the 1 km exclusion mask.

The outlines (POLY273_PATH: GPX walks of 273 plot boundaries, 2016-2023) come from the
CAPRESSA cooperative, shared by the project partner in April 2026 as further plots of the
cooperative, not marked as infested or not. They are not a test set because
it is not recorded whether the plots were still cocoa in 2019-2021 or 2023-2025. The script
records the number of outlines, the years of the walks (and how many walks have no time),
how many outlines lie within NEAR_M of a plot of the CSSVD set (load_cssvd, the paper's set),
and the coordinate_source counts of the CSSVD plots (a column of unknown documentation; not
used in the paper). No personal field of either file is read into the output.

Output: <results_root>/CAPRESSA_plots/summary.json (read by scripts/paper_tables_v2.py,
macros rqSetupExclCapressaPlots, rqSetupCapressaWalkYearMin/Max).

Usage: uv run python scripts/supplement/capressa_plots_summary.py
"""

from __future__ import annotations

import json
import subprocess

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import geopandas as gpd
import pandas as pd

NEAR_M = 100  # an outline counts as on a CSSVD farm when a CSSVD plot coordinate is this close
OUT = cc.RESULTS_ROOT / "CAPRESSA_plots" / "summary.json"


def main() -> None:
    raw = gpd.read_file(cc.require_path("capressa_outlines_gpkg", "CAPRESSA outlines"))
    outlines = gpd.GeoDataFrame(geometry=cc.positives_geometry(raw), crs=raw.crs).to_crs(cc.UTM_CRS)
    cssvd_all = cc.load_cssvd()
    cssvd = cssvd_all[["geometry"]].to_crs(cc.UTM_CRS)
    near = gpd.sjoin_nearest(outlines, cssvd, distance_col="d").groupby(level=0)["d"].min()
    t = pd.to_datetime(raw["time_start"], errors="coerce", utc=True)
    if t.isna().all():
        raise SystemExit(f"{cc.POLY273_PATH}: no walk has a time")
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=False
    ).stdout.strip()
    out = {
        "source": cc.POLY273_PATH,
        "cssvd_source": cc.CSSVD_PATH,
        "script": "scripts/supplement/capressa_plots_summary.py",
        "commit": commit,
        "n_outlines": len(raw),
        "n_cssvd_plots": len(cssvd),
        "n_cssvd_gps_device": int((cssvd_all["coordinate_source"] == "plot_gps_device").sum()),
        "near_m": NEAR_M,
        "n_near_cssvd": int((near <= NEAR_M).sum()),
        "walk_year_min": int(t.min().year),
        "walk_year_max": int(t.max().year),
        "n_without_time": int(t.isna().sum()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
