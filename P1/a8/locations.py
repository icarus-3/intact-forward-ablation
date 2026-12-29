"""Evaluation locations. Cache paths are deliberately separate from portable evidence."""

import os
from pathlib import Path
from design import RESULTS, ROOT

CACHE = Path(os.environ.get("A8_CACHE", ROOT / ".cache/a8")).resolve()
PROTOCOL = RESULTS / "protocol"
GEOMS = {"standard": "T", "short": "small_tee", "elbow": "L"}
SOURCES = {
    "novel": ("novel", False),
    "seen": ("seen", False),
    "cold": ("novel", True),
    "far": ("far", False),
    "origin": ("origin", True),
    "p0": ("p0", False),
    "p0cold": ("p0", True),
    **{g: (g, True) for g in GEOMS},
}
BATCH = 100
MAX = 50
DIM = 5
