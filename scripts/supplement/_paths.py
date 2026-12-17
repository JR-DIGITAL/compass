"""Puts scripts/ on sys.path, so a supplement script run as
`uv run python scripts/supplement/<name>.py` imports the shared modules (compass_common,
rq1_eval, ...) the way the scripts in scripts/ import each other. Import it first."""

import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
