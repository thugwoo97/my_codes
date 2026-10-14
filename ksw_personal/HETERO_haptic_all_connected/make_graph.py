r"""
기존 make_graph.py (C:\Users\User\Desktop\my_codes\ksw_personal copy\HOMO_no_haptic\make_graph.py) 는 메탈이 관여한 결합/ 메탈 비 관여 결합 으로만 분리해둠
본 파일의 경우 haptic결합이 포함되므로 (메탈 관여 / 메탈 비 관여 / haptic) 3가지 엣지 타입으로 구분
기존과 동일하게 리간드의 * 의 이웃 원자가 금속 원자와 결합하되, haptic 결합을 할 경우, 리간드 smiles에 [*:100]으로 표시될 것을 가정 후 만들면 됨.

(기존의 리간드는 [*:1] ~ [*:4] 로 표시었으며 이 경우 굳이 부여된 인덱스를 사용할 필요 없었음)
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data


# 기존 graph 생성 코드를 그대로 재사용
_KSW_PERSONAL_DIR = Path(__file__).resolve().parent.parent
if str(_KSW_PERSONAL_DIR) not in sys.path:
    sys.path.insert(0, str(_KSW_PERSONAL_DIR))

from HOMO_no_haptic import make_graph as _base_make_graph  # noqa: E402


METAL_ATOMIC_NUMBERS = _base_make_graph.METAL_ATOMIC_NUMBERS
METAL_SYMBOLS = _base_make_graph.METAL_SYMBOLS

EDGE_COVALENT = _base_make_graph.EDGE_COVALENT
EDGE_metal_ligand = _base_make_graph.EDGE_metal_ligand
EDGE_HAPTIC = 2

combine_fragments = _base_make_graph.combine_fragments
target_statistics = _base_make_graph.target_statistics


def _find_haptic_connection_indices(
    complex_smiles: str,
) -> tuple[int | None, set[int]]:
    """Return the new metal index and ligand indices marked by ``[*:100]`` ([*:100] = neighbor node of haptic nodes)."""
    mol = Chem.MolFromSmiles(str(complex_smiles).strip(), sanitize=False)
    if mol is None:
        raise ValueError(
            f"RDKit could not parse the complex SMILES: {complex_smiles!r}"
        )

    # '*'가 없는 일반 연결 그래프에는 haptic edge가 없다.
    if not any(
        atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() == 100
        for atom in mol.GetAtoms()
    ):
        return None, set()

    metal_old_indices = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS
    ]
    if len(metal_old_indices) != 1:
        # 동일한 검사는 기존 build_haptic_graph에서도 수행하지만,
        # 여기에서도 명확한 index를 얻기 위해 확인한다.
        raise ValueError(
            "Each haptic sample must contain exactly one metal atom; "
            f"found {len(metal_old_indices)} in {complex_smiles!r}."
        )

    real_old_indices = [
        atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 0
    ]
    old_to_new = {
        old_idx: new_idx
        for new_idx, old_idx in enumerate(real_old_indices)
    }
    metal_idx = old_to_new[metal_old_indices[0]]

    haptic_indices: set[int] = set()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0 or atom.GetAtomMapNum() != 100:
            continue

        neighbours = [
            neighbour.GetIdx()
            for neighbour in atom.GetNeighbors()
            if neighbour.GetAtomicNum() != 0
        ]
        if not neighbours:
            raise ValueError(
                f"A '[*:100]' marker has no ligand neighbour in "
                f"{complex_smiles!r}."
            )

        for neighbour_old_idx in neighbours:
            neighbour_idx = old_to_new[neighbour_old_idx]
            if neighbour_idx != metal_idx:
                haptic_indices.add(neighbour_idx)

    return metal_idx, haptic_indices


def build_haptic_graph(
    full_node_features: bool,
    complex_smiles: str,
    *,
    require_binding_markers: bool = True,
) -> Data:
    """Build the original graph, then relabel ``[*:100]`` edges as haptic."""
    graph = _base_make_graph.build_haptic_graph(
        full_node_features,
        complex_smiles,
        require_binding_markers=require_binding_markers,
    )

    metal_idx, haptic_indices = _find_haptic_connection_indices(complex_smiles)
    if metal_idx is None or not haptic_indices:
        return graph

    source, target = graph.edge_index
    for ligand_idx in haptic_indices:
        haptic_edge_mask = (
            ((source == metal_idx) & (target == ligand_idx))
            | ((source == ligand_idx) & (target == metal_idx))
        )
        graph.edge_type[haptic_edge_mask] = EDGE_HAPTIC
        graph.edge_attr[haptic_edge_mask, 1] = float(EDGE_HAPTIC)

    return graph


class HapticGraphDataset(_base_make_graph.HapticGraphDataset):
    """Original dataset using the three-edge-type haptic graph builder."""

    def __getitem__(self, index: int) -> Data:
        row = self.table.iloc[index]
        whole_mol_smiles = self._complex_smiles(row)
        graph = build_haptic_graph(
            self.use_full_node_features,
            whole_mol_smiles,
            require_binding_markers=self.require_binding_markers,
        )

        target = row[list(self.target_columns)].to_numpy(dtype=np.float32)
        if self.target_mean is not None and self.target_std is not None:
            target = (target - self.target_mean) / self.target_std

        graph.y = torch.from_numpy(target).view(1, -1)
        graph.sample_id = torch.tensor([index], dtype=torch.long)
        return graph


class HapticGraphDataset_graph_to_disk(_base_make_graph.HapticGraphDataset_graph_to_disk):
    """Original dataset using the three-edge-type haptic graph builder."""

    def __getitem__(self, index: int) -> Data:
        row = self.table.iloc[index]
        whole_mol_smiles = self._complex_smiles(row)
        graph = build_haptic_graph(
            self.use_full_node_features,
            whole_mol_smiles,
            require_binding_markers=self.require_binding_markers,
        )

        target = row[list(self.target_columns)].to_numpy(dtype=np.float32)
        if self.target_mean is not None and self.target_std is not None:
            target = (target - self.target_mean) / self.target_std

        graph.y = torch.from_numpy(target).view(1, -1)
        graph.sample_id = torch.tensor([index], dtype=torch.long)
        return graph


__all__ = [
    "EDGE_COVALENT",
    "EDGE_metal_ligand",
    "EDGE_HAPTIC",
    "HapticGraphDataset",
    "HapticGraphDataset_graph_to_disk",
    "METAL_ATOMIC_NUMBERS",
    "METAL_SYMBOLS",
    "build_haptic_graph",
    "combine_fragments",
    "target_statistics",
]

