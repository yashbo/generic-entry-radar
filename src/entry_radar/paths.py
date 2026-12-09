"""Repository-relative locations. `RADAR_ROOT` overrides the root (e.g. a mounted data volume in a container)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("RADAR_ROOT", Path(__file__).resolve().parents[2]))
