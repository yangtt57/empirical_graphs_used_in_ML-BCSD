"""Lightweight expansion of portable artifact path variables.

Keep this module free of ML and logging dependencies so launchers can inspect
configuration files and provide ``--help`` in a minimal Python environment.
"""

from __future__ import annotations

import os
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", CODE_ROOT)).expanduser()
RESULTS_ROOT = Path(
    os.environ.get("MLBCSD_RESULTS_ROOT", CODE_ROOT / "Outputs")
).expanduser()
RUNTIME_PATH_DEFAULTS = {
    "MLBCSD_CODE_ROOT": str(CODE_ROOT),
    "MLBCSD_DATA_ROOT": str(DATA_ROOT),
    "MLBCSD_RESULTS_ROOT": str(RESULTS_ROOT),
}


def expand_runtime_vars(value):
    """Expand portable path tokens recursively in JSON-compatible objects."""
    if isinstance(value, dict):
        return {key: expand_runtime_vars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_runtime_vars(item) for item in value]
    if isinstance(value, tuple):
        return tuple(expand_runtime_vars(item) for item in value)
    if not isinstance(value, str):
        return value

    expanded = value
    for name, default in RUNTIME_PATH_DEFAULTS.items():
        expanded = expanded.replace(
            "${" + name + "}", os.environ.get(name, default)
        )
    return os.path.expanduser(os.path.expandvars(expanded))
