r"""
기존 make_graph.py (C:\Users\User\Desktop\my_codes\ksw_personal copy\HOMO_no_haptic\make_graph.py) 는 메탈이 관여한 결합/ 메탈 비 관여 결합 으로만 분리해둠
본 파일의 경우 haptic결합이 포함되므로 (메탈 관여 / 메탈 비 관여 / haptic) 3가지 엣지 타입으로 구분
haptic 결합을 할 경우 리간드 smiles에 [*:100]으로 표시하고, 그 이웃 원자들을 가상노드에 연결한 뒤 가상노드와 금속을 연결함.

(기존의 리간드는 [*:1] ~ [*:4] 로 표시었으며 이 경우 굳이 부여된 인덱스를 사용할 필요 없었음)
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data


# 기존 graph 생성 코드를 그대로 재사용한다.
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


def _find_haptic_connection_groups(
    complex_smiles: str,
) -> tuple[int | None, list[set[int]]]:
    """Return the metal index and one marked-atom set per haptic ligand."""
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
        return None, []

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

    # 서로 분리된 haptic ligand가 여러 개라면 각각 별도의 가상노드를
    # 만들 수 있도록 원래 SMILES fragment 단위로 결합 원자를 묶는다.
    fragment_by_old_idx: dict[int, int] = {}
    for fragment_idx, fragment in enumerate(
        Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False)
    ):
        for old_idx in fragment:
            fragment_by_old_idx[old_idx] = fragment_idx

    haptic_groups_old: dict[int, set[int]] = {}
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
            if neighbour_old_idx == metal_old_indices[0]:
                continue
            fragment_idx = fragment_by_old_idx[neighbour_old_idx]
            haptic_groups_old.setdefault(fragment_idx, set()).add(
                neighbour_old_idx
            )

    haptic_groups = [
        {old_to_new[old_idx] for old_idx in old_indices}
        for _, old_indices in sorted(haptic_groups_old.items())
        if old_indices
    ]
    return metal_idx, haptic_groups


def build_haptic_graph(
    full_node_features: bool,
    complex_smiles: str,
    *,
    require_binding_markers: bool = True,
) -> Data:
    """Replace direct haptic edges with ligand-virtual-metal connections."""
    graph = _base_make_graph.build_haptic_graph(
        full_node_features,
        complex_smiles,
        require_binding_markers=require_binding_markers,
    )

    # full feature를 사용한 원본 builder가 '*' 행까지 x에 포함한 경우,
    # z와 동일하게 실제 원자 행만 남긴다.
    if graph.x.size(0) != graph.z.numel():
        mol = Chem.MolFromSmiles(
            str(complex_smiles).strip(), sanitize=False
        )
        real_old_indices = [
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() != 0
        ]
        graph.x = graph.x[real_old_indices]

    metal_idx, haptic_groups = _find_haptic_connection_groups(complex_smiles)
    if metal_idx is None or not haptic_groups:
        graph.virtual_node_mask = torch.zeros(
            graph.num_nodes, dtype=torch.bool
        )
        graph.num_virtual_nodes = torch.tensor([0], dtype=torch.long)
        return graph

    all_haptic_indices = set().union(*haptic_groups)

    # 기존 builder가 만든 금속-haptic 원자의 직접 연결은 제거한다.
    source, target = graph.edge_index
    direct_haptic_mask = torch.zeros(
        graph.edge_index.size(1), dtype=torch.bool
    )
    for ligand_idx in all_haptic_indices:
        direct_haptic_mask |= (
            ((source == metal_idx) & (target == ligand_idx))
            | ((source == ligand_idx) & (target == metal_idx))
        )
    keep_mask = ~direct_haptic_mask
    graph.edge_index = graph.edge_index[:, keep_mask]
    graph.edge_attr = graph.edge_attr[keep_mask]
    graph.edge_type = graph.edge_type[keep_mask]

    num_original_nodes = graph.z.numel()
    num_virtual_nodes = len(haptic_groups)

    # 가상노드는 실제 원소가 아니므로 z=0, x=0으로 두고 모델에서 별도의
    # 학습 가능한 virtual-node embedding을 할당한다.
    graph.z = torch.cat(
        [
            graph.z,
            torch.zeros(num_virtual_nodes, dtype=graph.z.dtype),
        ],
        dim=0,
    )
    graph.x = torch.cat(
        [
            graph.x,
            torch.zeros(
                (num_virtual_nodes, graph.x.size(1)),
                dtype=graph.x.dtype,
            ),
        ],
        dim=0,
    )
    graph.binding_mask = torch.cat(
        [
            graph.binding_mask,
            torch.zeros(num_virtual_nodes, dtype=torch.bool),
        ],
        dim=0,
    )
    graph.metal_mask = torch.cat(
        [
            graph.metal_mask,
            torch.zeros(num_virtual_nodes, dtype=torch.bool),
        ],
        dim=0,
    )
    graph.dissociation_mask = torch.cat(
        [
        graph.dissociation_mask,
        torch.zeros(num_virtual_nodes, dtype=torch.bool),
        ],
    dim=0,
    )
    graph.virtual_node_mask = torch.cat(
        [
            torch.zeros(num_original_nodes, dtype=torch.bool),
            torch.ones(num_virtual_nodes, dtype=torch.bool),
        ],
        dim=0,
    )

    new_edges: list[tuple[int, int]] = []
    for group_offset, haptic_indices in enumerate(haptic_groups):
        virtual_idx = num_original_nodes + group_offset

        # haptic ligand 원자들 <-> 가상노드
        for ligand_idx in sorted(haptic_indices):
            new_edges.append((ligand_idx, virtual_idx))
            new_edges.append((virtual_idx, ligand_idx))

        # 가상노드 <-> 중심 금속: haptic ligand 하나당 한 쌍의 양방향 edge
        new_edges.append((virtual_idx, metal_idx))
        new_edges.append((metal_idx, virtual_idx))

    new_edge_index = (
        torch.tensor(new_edges, dtype=torch.long).t().contiguous()
    )
    new_edge_type = torch.full(
        (len(new_edges),),
        EDGE_HAPTIC,
        dtype=torch.long,
    )
    new_edge_attr = torch.column_stack(
        [
            torch.ones(len(new_edges), dtype=torch.float),
            new_edge_type.to(dtype=torch.float),
        ]
    )

    graph.edge_index = torch.cat(
        [graph.edge_index, new_edge_index], dim=1
    )
    graph.edge_attr = torch.cat(
        [graph.edge_attr, new_edge_attr], dim=0
    )
    graph.edge_type = torch.cat(
        [graph.edge_type, new_edge_type], dim=0
    )
    graph.num_virtual_nodes = torch.tensor(
        [num_virtual_nodes], dtype=torch.long
    )

    return graph


def _build_sample_graph(dataset, index: int) -> Data:
    """dataset의 index번째 행을 가상노드가 반영된 그래프(+타겟)로 변환."""
    row = dataset.table.iloc[index]
    whole_mol_smiles = dataset._complex_smiles(row)
    graph = build_haptic_graph(
        dataset.use_full_node_features,
        whole_mol_smiles,
        require_binding_markers=dataset.require_binding_markers,
    )

    if dataset.learning:
        target = row[list(dataset.target_columns)].to_numpy(dtype=np.float32)
        if dataset.target_mean is not None and dataset.target_std is not None:
            target = (target - dataset.target_mean) / dataset.target_std
        graph.y = torch.from_numpy(target).view(1, -1)
    else:
        graph.y = None

    graph.sample_id = torch.tensor([index], dtype=torch.long)
    return graph


class HapticGraphDataset(_base_make_graph.HapticGraphDataset):
    def __getitem__(self, index: int) -> Data:
        return _build_sample_graph(self, index)


class HapticGraphDataset_InMemory(_base_make_graph.HapticGraphDataset_InMemory):
    # 부모 __init__ 안에서 _build_all_graphs_in_memory -> _build_single_graph가
    # 호출되므로, 이 메서드만 바꾸면 RAM에 올라가는 그래프가 가상노드 버전이 된다.
    def _build_single_graph(self, index: int) -> Data:
        return _build_sample_graph(self, index)


class HapticGraphDataset_graph_to_disk(_base_make_graph.HapticGraphDataset_graph_to_disk):
    # cache_dir에 이미 graph_{index}.pt가 있으면 재생성하지 않으므로,
    # 다른 버전(HOMO_no_haptic 등) 캐시와 같은 폴더를 쓰면 가상노드가 반영되지 않는다.
    def _build_single_graph(self, index: int) -> Data:
        return _build_sample_graph(self, index)


__all__ = [
    "EDGE_COVALENT",
    "EDGE_metal_ligand",
    "EDGE_HAPTIC",
    "HapticGraphDataset",
    "HapticGraphDataset_InMemory",
    "HapticGraphDataset_graph_to_disk",
    "METAL_ATOMIC_NUMBERS",
    "METAL_SYMBOLS",
    "build_haptic_graph",
    "combine_fragments",
    "target_statistics",
]

