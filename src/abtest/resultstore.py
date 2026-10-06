"""Write study results to disk as they are produced.

Each study script writes one JSON file under results/. Figures and the findings
document read those files rather than recomputing, which means the slow part
runs once and the presentation layer is instant.

Writes are atomic: the payload goes to a temporary file in the same directory
and is then renamed over the target. A rename within a directory is atomic on
both Windows and POSIX, so a script killed mid-write leaves the previous good
file intact rather than a truncated one. That matters because these scripts are
the slow part of the project and getting interrupted is a normal event.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars and arrays into plain JSON types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and (np.isinf(obj) or np.isnan(obj)):
        # JSON has no Infinity. Emit null so the file stays parseable by any
        # reader rather than relying on Python's non-standard extension.
        return None
    return obj


def save(name: str, payload: dict, results_dir: Path | None = None) -> Path:
    """Atomically write a result payload to results/<name>.json."""
    directory = results_dir or RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{name}.json"
    tmp = directory / f".{name}.json.tmp"
    tmp.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def load(name: str, results_dir: Path | None = None) -> dict:
    """Read a result payload back."""
    directory = results_dir or RESULTS_DIR
    path = directory / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run the script that produces it; see the "
            f"reproduction section of README.md for the order.")
    return json.loads(path.read_text(encoding="utf-8"))


def exists(name: str, results_dir: Path | None = None) -> bool:
    return ((results_dir or RESULTS_DIR) / f"{name}.json").exists()
