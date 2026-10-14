"""Reuse the HOMO graph builder; edge types are separated inside the model."""

from __future__ import annotations

from pathlib import Path
import sys


# Allow this file to work when learning.ipynb is launched from this directory.
_KSW_PERSONAL_DIR = Path(__file__).resolve().parent.parent
if str(_KSW_PERSONAL_DIR) not in sys.path:
    sys.path.insert(0, str(_KSW_PERSONAL_DIR))

from HOMO_no_haptic.make_graph import (  # noqa: E402
    EDGE_metal_ligand,
    EDGE_COVALENT,
    HapticGraphDataset,
    HapticGraphDataset_graph_to_disk,
    METAL_ATOMIC_NUMBERS,
    METAL_SYMBOLS,
    build_haptic_graph,
    combine_fragments,
    target_statistics,
)

__all__ = [
    "EDGE_metal_ligand",
    "EDGE_COVALENT",
    "HapticGraphDataset",
    "HapticGraphDataset_graph_to_disk",
    "METAL_ATOMIC_NUMBERS",
    "METAL_SYMBOLS",
    "build_haptic_graph",
    "combine_fragments",
    "target_statistics",
]
