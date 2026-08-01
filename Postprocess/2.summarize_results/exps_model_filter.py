# -*- coding: utf-8 -*-
"""
Heuristics to infer model family from an experiment directory basename under
Outputs/EXPs (e.g. ``acfg-hbmp-gin`` -> ``gin``, ``acfg-foo-sgformer`` ->
``sgformer``). If the last ``-`` segment is not a known model tag, the run is
treated as **ggnn** (no explicit model suffix in the name = ggnn, per project convention).
"""

from __future__ import annotations

from pathlib import Path

# Last path segment after splitting on ``-``; extend if you add new families.
KNOWN_MODEL_SUFFIXES = frozenset({"gin", "ggnn", "s2v", "sgformer"})


def infer_model_from_experiment_dirname(exp_dirname: str) -> str:
    name = exp_dirname.strip().rstrip("/")
    if not name:
        return "ggnn"
    last = name.split("-")[-1]
    if last in KNOWN_MODEL_SUFFIXES:
        return last
    return "ggnn"


def experiment_dirname_for_path_under_root(root: Path, path: Path) -> str | None:
    """
    Name of the top-level experiment folder under ``root`` (e.g. ``acfg-foo-gin``),
    or ``root.name`` when the walk path starts with ``Output-`` (scans rooted
    at a single graph folder).
    """
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        return None
    if not rel.parts:
        return None
    p0 = rel.parts[0]
    if p0.startswith("Output-"):
        return root.resolve().name
    return p0


def path_matches_model_filter(
    root: Path,
    path: Path,
    wanted: set[str] | None,
) -> bool:
    """
    If ``wanted`` is None, all paths match. Otherwise keep paths whose
    experiment folder's inferred model is in ``wanted`` (lowercase).
    """
    if not wanted:
        return True
    exp = experiment_dirname_for_path_under_root(root, path)
    if exp is None:
        return True
    return infer_model_from_experiment_dirname(exp) in wanted


def normalize_model_filter(models: list[str] | None) -> set[str] | None:
    if not models:
        return None
    return {m.strip().lower() for m in models if m.strip()}
