from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = _REPO_ROOT / "Results"
CANONICAL_RQ2_DIR = RESULTS_ROOT / "RQ2"
VULN_DIR = RESULTS_ROOT / "vuln_results"
COMBINE_DIR = RESULTS_ROOT / "vuln_results_combine"
COMPARE_DIR = RESULTS_ROOT / "vuln_results_compare"

# Paper display labels (heatmap axis order)
HEATMAP_LABELS = [
    "A-CFG", "A-BDG", "P-DDSG", "P-DFG", "M-LSFG",
    "M-CFG", "P-CFG", "P-PDG", "P-SOG",
]

# Histogram subplot order (differs from heatmap)
HIST_LABELS = [
    "A-CFG", "M-CFG", "P-CFG", "P-DFG", "P-DDSG",
    "M-LSFG", "P-PDG", "A-BDG", "P-SOG",
]

SHORT_NAMES = ["acfg", "bdg", "ddsg", "dfg", "lsfg", "mcfg", "pcfg", "pdg", "sog"]

SHORT_TO_HEATMAP_IDX = {s: i for i, s in enumerate(SHORT_NAMES)}
HIST_SHORT_NAMES = ["acfg", "mcfg", "pcfg", "dfg", "ddsg", "lsfg", "pdg", "bdg", "sog"]

# Accepted-paper Results/ filenames (P-CFG used a hyphen in the original export).
GGNN_VULN_FILES = {
    "acfg": "acfg_ggnn.txt",
    "bdg": "bdg_ggnn.txt",
    "ddsg": "ddsg_ggnn.txt",
    "dfg": "dfg_ggnn.txt",
    "lsfg": "lsfg_ggnn.txt",
    "mcfg": "mcfg_ggnn.txt",
    "pcfg": "pcfg-ggnn.txt",
    "pdg": "pdg_ggnn.txt",
    "sog": "sog_ggnn.txt",
}

S2V_VULN_FILES = {
    "acfg": "acfg_s2v.txt",
    "bdg": "bdg_s2v.txt",
    "ddsg": "ddsg_s2v.txt",
    "dfg": "dfg_s2v.txt",
    "lsfg": "lsfg_s2v.txt",
    "mcfg": "mcfg_s2v.txt",
    "pcfg": "pcfg-s2v.txt",
    "pdg": "pdg_s2v.txt",
    "sog": "sog_s2v.txt",
}

_MACRO_RE = re.compile(
    r"(?:Average Recall \(Macro\)|平均 Recall \(Macro\)):\s*([\d\.]+)%"
)
_HIST_HEADER_RE = re.compile(r"Recall distribution histogram|Recall 分布直方图")
_HIST_ROW_RE = re.compile(r"\[([\d\.]+),\s*([\d\.]+)\)\s*\|\s*(\d+)")
_COMBINE_NAME_RE = re.compile(r"^([a-z]+)_([a-z]+)_ggnn(?:\.txt)?$")
_COMBINE_RECALL_RE = re.compile(
    r"(?:Combined method|组合方法).*?(?:Average|平均) Recall:\s*([\d\.]+)%",
    re.DOTALL,
)
_OVERLAP_RE = re.compile(
    r"(?:Overlap Coefficient|重叠系数 \(Overlap Coefficient\)):\s*([0-9\.]+)"
)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_macro_recall(path: Path) -> float:
    text = _read_text(path)
    match = _MACRO_RE.search(text)
    if not match:
        raise ValueError(f"Macro recall not found in {path}")
    return float(match.group(1)) / 100.0


def parse_histogram_counts(path: Path) -> tuple[list[int], float]:
    text = _read_text(path)
    macro_match = _MACRO_RE.search(text)
    if not macro_match:
        raise ValueError(f"Macro recall not found in {path}")
    macro = float(macro_match.group(1)) / 100.0

    counts: list[int] = []
    in_hist = False
    for line in text.splitlines():
        if _HIST_HEADER_RE.search(line):
            in_hist = True
            continue
        if not in_hist:
            continue
        row = _HIST_ROW_RE.search(line)
        if row:
            counts.append(int(row.group(3)))
    if len(counts) != 10:
        raise ValueError(f"Expected 10 histogram bins in {path}, got {len(counts)}")
    return counts, macro


def _parse_combine_recall(text: str) -> float | None:
    match = _COMBINE_RECALL_RE.search(text)
    if not match:
        return None
    return float(match.group(1)) / 100.0


def _load_canonical_matrix(filename: str) -> np.ndarray | None:
    """Load a paper matrix when the curated CSV is present.

    The raw vulnerability-search logs are intentionally distributed outside
    Git.  Curated matrix CSVs keep the camera-ready plotting path lightweight
    while the legacy log parser below remains available for full reruns.
    """
    path = CANONICAL_RQ2_DIR / filename
    if not path.is_file():
        return None

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)

    if not rows or rows[0][1:] != HEATMAP_LABELS:
        raise ValueError(f"Unexpected header in {path}")
    if [row[0] for row in rows[1:]] != HEATMAP_LABELS:
        raise ValueError(f"Unexpected row order in {path}")

    matrix = np.asarray([[float(value) for value in row[1:]] for row in rows[1:]])
    expected = (len(HEATMAP_LABELS), len(HEATMAP_LABELS))
    if matrix.shape != expected:
        raise ValueError(f"Expected {expected} matrix in {path}, got {matrix.shape}")
    if not np.allclose(matrix, matrix.T, atol=1e-12):
        raise ValueError(f"Matrix is not symmetric: {path}")
    return matrix


def load_combination_matrix() -> np.ndarray:
    """9x9 matrix: diagonal = single-graph macro; off-diagonal = combine recall."""
    canonical = _load_canonical_matrix("figure5_rrf_recall_matrix.csv")
    if canonical is not None:
        return canonical

    n = len(SHORT_NAMES)
    matrix = np.zeros((n, n))

    for short, fname in GGNN_VULN_FILES.items():
        idx = SHORT_TO_HEATMAP_IDX[short]
        matrix[idx, idx] = parse_macro_recall(VULN_DIR / fname)

    for path in COMBINE_DIR.iterdir():
        if not path.is_file():
            continue
        match = _COMBINE_NAME_RE.match(path.name)
        if not match:
            continue
        s1, s2 = match.group(1), match.group(2)
        if s1 not in SHORT_TO_HEATMAP_IDX or s2 not in SHORT_TO_HEATMAP_IDX:
            continue
        val = _parse_combine_recall(_read_text(path))
        if val is None:
            continue
        i, j = SHORT_TO_HEATMAP_IDX[s1], SHORT_TO_HEATMAP_IDX[s2]
        matrix[i, j] = val
        matrix[j, i] = val
    return matrix


def load_overlap_matrix() -> np.ndarray:
    """9x9 overlap coefficient matrix (diagonal = 1)."""
    canonical = _load_canonical_matrix("figure5_overlap_matrix.csv")
    if canonical is not None:
        return canonical

    n = len(SHORT_NAMES)
    matrix = np.eye(n)
    missing: list[str] = []

    for i, s1 in enumerate(SHORT_NAMES):
        for j, s2 in enumerate(SHORT_NAMES):
            if i >= j:
                continue
            path = COMPARE_DIR / f"compare_compare_{s1}_{s2}_ggnn.txt"
            if not path.is_file():
                path = COMPARE_DIR / f"compare_compare_{s2}_{s1}_ggnn.txt"
            if not path.is_file():
                missing.append(f"{s1}_{s2}")
                continue
            match = _OVERLAP_RE.search(_read_text(path))
            if not match:
                missing.append(f"{s1}_{s2}")
                continue
            val = float(match.group(1))
            matrix[i, j] = val
            matrix[j, i] = val

    if missing:
        raise FileNotFoundError(
            "Missing overlap compare results for pairs: "
            + ", ".join(missing[:8])
            + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else "")
            + f"\nExpected files under {COMPARE_DIR}"
        )
    return matrix


def load_histogram_data() -> list[dict[str, tuple[list[int], float]]]:
    """One entry per HIST_LABELS subplot: {'GGNN': (counts, mean), 'S2V': ...}."""
    canonical = CANONICAL_RQ2_DIR / "figure4_histogram_counts.csv"
    if canonical.is_file():
        by_key: dict[tuple[str, str], tuple[list[int], float]] = {}
        with canonical.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                counts = [int(row[f"bin_{idx}"]) for idx in range(10)]
                by_key[(row["graph"], row["backbone"])] = (
                    counts,
                    float(row["mean_recall"]),
                )
        return [
            {
                "GGNN": by_key[(short, "GGNN")],
                "S2V": by_key[(short, "S2V")],
            }
            for short in HIST_SHORT_NAMES
        ]

    rows: list[dict[str, tuple[list[int], float]]] = []
    for short in HIST_SHORT_NAMES:
        ggnn_path = VULN_DIR / GGNN_VULN_FILES[short]
        s2v_path = VULN_DIR / S2V_VULN_FILES[short]
        rows.append({
            "GGNN": parse_histogram_counts(ggnn_path),
            "S2V": parse_histogram_counts(s2v_path),
        })
    return rows
