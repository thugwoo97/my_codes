r'''
C:\Users\User\Desktop\my_codes\my_local\ksw_personal\HOMO_no_haptic\make_graph.py 파일을 최대한 벤치마킹 해서 만들기:

metalmetal_column, ligand_columns 내부의 각 칼럼의 smiles에 대해 각각의 graph를 만듦 (이후 각각에 대해 GNN 통과 예정)
노드 피쳐는 C:\Users\User\Desktop\my_codes\my_local\ksw_personal\HOMO_no_haptic\make_graph.py 에서 complex colume이 없고
full node feature를 사용할 떄처럼 (더미 원자는 제거)
여기에 추가 노드 칼럼: 금속과 집적 연결되는 원자인지 여부 feature 추가 (비연결/연결) --> one hot encoding으로 2차원으로 추가


이렇게 만들어진 메탈, 그리고 약 4개의 리간드 smiles(총 5개 혹은 그 이상의 graph) 들을 토큰으로 하여 transformer를 통과시킬 예정인데
'''

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import Dataset
from torch_geometric.data import Data


_KSW_PERSONAL_DIR = Path(__file__).resolve().parent.parent
if str(_KSW_PERSONAL_DIR) not in sys.path:
    sys.path.insert(0, str(_KSW_PERSONAL_DIR))

from HOMO_no_haptic import make_graph as _base_make_graph  # noqa: E402


METAL_ATOMIC_NUMBERS = _base_make_graph.METAL_ATOMIC_NUMBERS
METAL_SYMBOLS = _base_make_graph.METAL_SYMBOLS
make_node_feature = _base_make_graph.make_node_feature
one_of_k_encoding = _base_make_graph.one_of_k_encoding
target_statistics = _base_make_graph.target_statistics
_normalise_metal_smiles = _base_make_graph._normalise_metal_smiles
_parse_unsanitized = _base_make_graph._parse_unsanitized


def atom_binding(is_binding: bool) -> np.ndarray:
    # [비연결, 연결]
    return np.array(one_of_k_encoding(bool(is_binding), [False, True])).astype(int)


def build_fragment_graph(
    smiles: str,
    *,
    is_metal: bool,
    require_binding_markers: bool = True,
) -> Data:
    """Convert one metal or ligand SMILES into an independent PyG graph."""
    smiles = str(smiles).strip()
    mol = _parse_unsanitized(smiles)

    real_old_indices = [
        atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 0
    ]
    if not real_old_indices:
        raise ValueError(f"No real atom was found in {smiles!r}.")
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(real_old_indices)}

    # '*'의 이웃 원자 = 금속과 직접 연결되는 원자
    binding_old_indices = {
        neighbour.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 0
        for neighbour in atom.GetNeighbors()
        if neighbour.GetAtomicNum() != 0
    }

    if is_metal:
        if not any(
            mol.GetAtomWithIdx(idx).GetAtomicNum() in METAL_ATOMIC_NUMBERS
            for idx in real_old_indices
        ):
            raise ValueError(f"The metal fragment contains no metal atom: {smiles!r}.")
    elif require_binding_markers and not binding_old_indices:
        raise ValueError(f"No metal-binding '*' marker was found in {smiles!r}.")

    atomic_numbers = torch.tensor(
        [mol.GetAtomWithIdx(idx).GetAtomicNum() for idx in real_old_indices],
        dtype=torch.long,
    )
    binding_mask = torch.tensor(
        [idx in binding_old_indices for idx in real_old_indices],
        dtype=torch.bool,
    )

    base_feature = make_node_feature(mol, real_old_indices)
    binding_feature = np.vstack([atom_binding(flag) for flag in binding_mask.tolist()])
    atom_feature = torch.tensor(
        np.hstack([base_feature, binding_feature]),
        dtype=torch.float,
    )

    directed_edges: dict[tuple[int, int], float] = {}
    for bond in mol.GetBonds():
        begin_old = bond.GetBeginAtomIdx()
        end_old = bond.GetEndAtomIdx()
        if begin_old not in old_to_new or end_old not in old_to_new:
            continue  # discard bonds involving a '*' marker
        begin = old_to_new[begin_old]
        end = old_to_new[end_old]
        bond_order = float(bond.GetBondTypeAsDouble())
        directed_edges[(begin, end)] = bond_order
        directed_edges[(end, begin)] = bond_order

    sorted_edges = sorted(directed_edges)
    if sorted_edges:
        edge_index = torch.tensor(sorted_edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(
            [[directed_edges[edge]] for edge in sorted_edges], dtype=torch.float
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float)

    return Data(
        x=atom_feature,
        z=atomic_numbers,
        edge_index=edge_index,
        edge_attr=edge_attr,
        binding_mask=binding_mask,
    )


def build_fragment_complex_graph(
    metal_smiles: object,
    ligand_smiles: Sequence[object],
    *,
    require_binding_markers: bool = True,
) -> Data:
    """Pack the metal graph and every ligand graph into one disconnected Data.

    Fragment 사이에는 edge가 없으므로 GCN에서는 각 그래프가 독립적으로 처리된다.
    ``fragment_id``는 노드가 속한 fragment 번호(0 = 금속)이며, 모델에서 이를
    기준으로 pooling해 fragment별 토큰을 만든다.
    """
    if pd.isna(metal_smiles):
        raise ValueError("The metal SMILES cell is empty.")

    fragments = [
        build_fragment_graph(_normalise_metal_smiles(metal_smiles), is_metal=True)
    ]
    for value in ligand_smiles:
        if pd.isna(value) or not str(value).strip():
            continue
        fragments.append(
            build_fragment_graph(
                value,
                is_metal=False,
                require_binding_markers=require_binding_markers,
            )
        )
    if len(fragments) == 1:
        raise ValueError("No ligand SMILES were supplied.")

    xs, zs, edge_indices, edge_attrs, binding_masks, fragment_ids = [], [], [], [], [], []
    node_offset = 0
    for fragment_number, fragment in enumerate(fragments):
        num_nodes = fragment.x.size(0)
        xs.append(fragment.x)
        zs.append(fragment.z)
        edge_indices.append(fragment.edge_index + node_offset)
        edge_attrs.append(fragment.edge_attr)
        binding_masks.append(fragment.binding_mask)
        fragment_ids.append(torch.full((num_nodes,), fragment_number, dtype=torch.long))
        node_offset += num_nodes

    num_fragments = len(fragments)
    return Data(
        x=torch.cat(xs, dim=0),
        z=torch.cat(zs, dim=0),
        edge_index=torch.cat(edge_indices, dim=1),
        edge_attr=torch.cat(edge_attrs, dim=0),
        binding_mask=torch.cat(binding_masks, dim=0),
        # 이름에 'index'가 들어가면 PyG가 batching 시 num_nodes만큼 값을 더해버리므로 'id'를 사용
        fragment_id=torch.cat(fragment_ids, dim=0),
        fragment_is_metal=torch.tensor(
            [True] + [False] * (num_fragments - 1), dtype=torch.bool
        ),
        num_fragments=torch.tensor([num_fragments], dtype=torch.long),
    )


class FragmentGraphDataset(Dataset):
    """CSV-backed dataset that returns one packed fragment graph per complex.

    Targets are standardised only when both ``target_mean`` and ``target_std``
    are provided. NaN targets are preserved for masked multi-task loss.
    """

    def __init__(
        self,
        csv_path: str | Path,
        *,
        metal_column: str,
        ligand_columns: Sequence[str],
        target_columns: Sequence[str] = ("HOMO", "LUMO"),
        target_mean: Optional[Sequence[float]] = None,
        target_std: Optional[Sequence[float]] = None,
        require_binding_markers: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.table = pd.read_csv(self.csv_path)
        self.target_columns = tuple(target_columns)
        self.metal_column = metal_column
        self.ligand_columns = tuple(ligand_columns)
        self.require_binding_markers = require_binding_markers

        if not self.ligand_columns:
            raise ValueError("At least one ligand column must be supplied.")

        required = set(self.target_columns)
        required.add(str(metal_column))
        required.update(self.ligand_columns)
        missing = required.difference(self.table.columns)
        if missing:
            raise KeyError(f"CSV columns are missing: {sorted(missing)}")

        if (target_mean is None) != (target_std is None):
            raise ValueError("target_mean and target_std must be supplied together.")
        self.target_mean = (
            None if target_mean is None else np.asarray(target_mean, dtype=np.float32)
        )
        self.target_std = (
            None if target_std is None else np.asarray(target_std, dtype=np.float32)
        )
        if self.target_mean is not None:
            expected = (len(self.target_columns),)
            if self.target_mean.shape != expected or self.target_std.shape != expected:
                raise ValueError(
                    f"target_mean and target_std must have shape {expected}."
                )
            if np.any(self.target_std <= 0):
                raise ValueError("Every target standard deviation must be positive.")

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int) -> Data:
        row = self.table.iloc[index]
        graph = build_fragment_complex_graph(
            row[self.metal_column],
            [row[column] for column in self.ligand_columns],
            require_binding_markers=self.require_binding_markers,
        )
        target = row[list(self.target_columns)].to_numpy(dtype=np.float32)
        if self.target_mean is not None and self.target_std is not None:
            target = (target - self.target_mean) / self.target_std
        graph.y = torch.from_numpy(target).view(1, -1)
        graph.sample_id = torch.tensor([index], dtype=torch.long)
        return graph