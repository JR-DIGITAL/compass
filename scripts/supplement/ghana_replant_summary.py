"""Replanting dates of the Ghana farms (label dates against the 2019-2021 training window).

The CERSGIS reference dataset (cc.GHANA_COCOA_GPKG, layer cocoa_farms, the clip to the study
tiles that the paper uses) records per farm the "Last date of major replanting of new cocoa
trees" in Replant_Fr, a year, with UNKNOWN (9999) when the farmer did not know it. The script
counts the farms with a known year and those replanted after the training window (year >=
AFTER). A farm replanted after 2021 may be a new farm (no cocoa in 2019-2021) or an older farm
replanted (cocoa before), so the share is an upper bound on new farms among the known dates.
Only counts are written; no farm attribute or location enters the output.

Output: <results_root>/GHANA_replant/summary.json (read by scripts/paper_tables_v2.py,
sources key ghana_replant, macros rqSetupGhanaReplant...).

Usage: uv run python scripts/supplement/ghana_replant_summary.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import pyogrio

UNKNOWN = 9999
AFTER = 2022  # first year after the 2019-2021 training window
OUT = cc.RESULTS_ROOT / "GHANA_replant" / "summary.json"


def main() -> None:
    src = Path(cc.GHANA_COCOA_GPKG)
    df = pyogrio.read_dataframe(
        src, layer="cocoa_farms", columns=["Replant_Fr"], read_geometry=False
    )
    y = df["Replant_Fr"]
    if y.isna().any():
        raise SystemExit(f"{src}: Replant_Fr has missing values (expected {UNKNOWN} for unknown)")
    known = y[y != UNKNOWN]
    if known.max() > 2025 or known.min() < 1900:
        raise SystemExit(f"{src}: Replant_Fr years outside 1900-2025 ({known.min()}-{known.max()})")
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=False
    ).stdout.strip()
    out = {
        "source": str(src),
        "layer": "cocoa_farms",
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "field": "Replant_Fr",
        "unknown_code": UNKNOWN,
        "after_year": AFTER,
        "script": "scripts/supplement/ghana_replant_summary.py",
        "commit": commit,
        "n_farms": len(y),
        "n_unknown": int((y == UNKNOWN).sum()),
        "n_known": len(known),
        "n_after": int((known >= AFTER).sum()),
        "year_max": int(known.max()),
        "n_by_year_after": {
            str(k): int(v) for k, v in known[known >= AFTER].value_counts().sort_index().items()
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
