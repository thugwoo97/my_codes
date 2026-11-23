"""Graph construction for homogeneous, all-connected haptic complexes.

Input convention
----------------
The metal and ligands are disconnected SMILES fragments.  A dummy atom (``*``)
must be bonded to every ligand atom that coordinates to the metal. For an
eta-5 cyclopentadienyl-like fragment, all five ring atoms are marked::

    [Fe+2].*c1c(*)c(*)c(*)c1*

Dummy atoms are removed.  Their neighbouring atoms are then connected directly
to the single metal atom.  An eta-n ligand therefore creates n metal-ligand
edges.  Only atomic numbers are used as node input features.
"""



from __future__ import annotations

from pathlib import Path
import re
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import Dataset
from torch_geometric.data import Data
from tqdm import tqdm


METAL_ATOMIC_NUMBERS = frozenset(
    {
        3, 4, 11, 12, 13, 19, 20,
        
        # --- [사용자 추가 원소 및 엄밀한 화학적 분류 주석] ---
        32,  # Ge (저마늄): 엄밀히는 '준금속(Metalloid)'으로 분류됨
        34,  # Se (셀레늄): 엄밀히는 반응성이 풍부한 '비금속(Non-metal)'으로 분류됨
        52,  # Te (텔루륨): 엄밀히는 '준금속(Metalloid)'으로 분류됨
        # -----------------------------------------------------

        *range(21, 32),       # Sc(21) ~ Zn(31) -> Ti(22, 전이금속) 포함
        37, 38, 
        *range(39, 52),       # Y(39) ~ Sb(51) -> Zr(40, 전이금속) 포함
        55, 56, 
        *range(57, 85),       # La(57) ~ Po(84) -> Hf(72, 전이금속) 포함
        87, 88, 
        *range(89, 113),
    }
)

METAL_SYMBOLS = frozenset(
    Chem.GetPeriodicTable().GetElementSymbol(atomic_number)
    for atomic_number in METAL_ATOMIC_NUMBERS
)

EDGE_COVALENT = 0
EDGE_metal_ligand = 1



def _normalise_metal_smiles(value: object) -> str:
    """Convert a bare metal symbol such as ``Fe`` to the SMILES form ``[Fe]``."""
    text = str(value).strip()
    if re.fullmatch(r"[A-Z][a-z]?", text) and text in METAL_SYMBOLS:
        return f"[{text}]"
    # 'Sn([*:1])...'처럼 대괄호 없이 시작하는 금속은 SMILES 문법상 파싱되지 않는다.
    for length in (2, 1):
        symbol = text[:length]
        rest = text[length:]
        if (
            symbol in METAL_SYMBOLS
            and re.fullmatch(r"[A-Z][a-z]?", symbol)
            and (not rest or not rest[0].islower())
        ):
            return f"[{symbol}]{rest}"
    return text


def atom_symbol_HNums(atom):
    # 1. 원자 심볼 원-핫 인코딩
    symbol_encoded = one_of_k_encoding_unk(
        atom.GetSymbol(),
        ['C', 'N', 'O', 'S', 'H', 'F', 'Cl', 'Br', 'I', 'Se', 'Te', 'Si', 'P', 'B', 'Sn', 'Ge', 'Ti', 'Zr', 'Hf', 'unknown']
    )
    
    # 2. 수소 개수 안전하게 추출하기
    try:
        # 전형 원소들은 정상적으로 총 수소 개수를 계산합니다.
        num_hs = atom.GetTotalNumHs()
    except Exception:
        # 전이 금속 등에서 가전자 에러(Valence error)가 나면 
        # 에러를 내지 않고 안전하게 명시적 수소 수(보통 0)만 가져오거나 0으로 처리합니다.
        num_hs = atom.GetNumExplicitHs()
        
    hs_encoded = one_of_k_encoding(num_hs, [0, 1, 2, 3, 4])
    
    return np.array(symbol_encoded + hs_encoded)



def atom_degree(atom):
    return np.array(one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5 ,6])).astype(int) 


def atom_Aroma(atom):
    return np.array([atom.GetIsAromatic()]).astype(int)


def atom_Hybrid(atom):
    return np.array(one_of_k_encoding_unk(str(atom.GetHybridization()),['S','SP','SP2','SP3','SP2D','SP3D','SP3D2','unknown'])).astype(int)


def atom_ring(atom):
    return np.array([atom.IsInRing()]).astype(int)

def atom_FC(atom):
    return np.array(one_of_k_encoding_unk(atom.GetFormalCharge(), [-4,-3,-2,-1, 0, 1, 2, 3, 4])).astype(int)


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception("input {0} not in allowable set{1}:".format(x, allowable_set))
    return list(map(lambda s: x == s, allowable_set))


def one_of_k_encoding_unk(x, allowable_set):
    """Maps inputs not in the allowable set to the last element."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def _prepare_for_node_features(mol: Chem.Mol) -> Chem.Mol:
    # sanitize=False 분자는 수소 수, ring 정보, 혼성화가 계산되지 않은 상태라
    # GetTotalNumHs/IsInRing/GetHybridization이 에러 또는 잘못된 값을 준다.
    # 원자 순서를 유지한 복사본에서 전체 sanitize를 먼저 시도하고, 금속 원자가나
    # kekulize 문제로 실패하면 피쳐 계산에 필요한 정보만 부분적으로 계산한다.
    sanitized = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(sanitized)
        return sanitized
    except Exception:
        pass

    partial = Chem.Mol(mol)
    partial.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(partial)
    try:
        Chem.SetHybridization(partial)
    except Exception:
        pass
    return partial


def make_node_feature(mol, atom_indices=None):
    # atom_indices가 주어지면 해당 실제 원자들에 대해서만 피쳐를 생성한다.
    # 이를 통해 분리된 SMILES의 연결 위치 표시용 dummy atom('*')을 제외한다.
    mol = _prepare_for_node_features(mol)
    atoms = (
        mol.GetAtoms()
        if atom_indices is None
        else [mol.GetAtomWithIdx(idx) for idx in atom_indices]
    )
    feature_matrix=np.vstack([np.hstack([atom_symbol_HNums(atom),
                    atom_degree(atom),
                    atom_Aroma(atom),
                    atom_Hybrid(atom),
                    atom_ring(atom),
                    atom_FC(atom)]) for atom in atoms])
    return feature_matrix


def _parse_unsanitized(smiles: str) -> Chem.Mol:
    # Sanitisation before removing '*' can fail because its bond changes the
    # apparent valence of an aromatic binding atom. No electronic RDKit
    # descriptors are used here, so parsing without sanitisation is sufficient.
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"RDKit could not parse the complex SMILES: {smiles!r}")
    return mol


def build_haptic_graph(
    full_node_features: bool,
    complex_smiles: str,
    *,
    require_binding_markers: bool = True,
) -> Data:
    """Convert one marked organometallic complex into a homogeneous PyG graph.

    ``edge_attr`` has two columns: ``[bond_order, is_coordination]``.
    ``edge_type`` is 0 for an intraligand/covalent edge and 1 for a direct
    metal-ligand coordination edge.
    """
    mol = _parse_unsanitized(str(complex_smiles).strip())

##############

    # 이미 하나의 연결된 그래프라면 금속 및 '*' 마커를 전혀 검사하지 않고,
    # SMILES에 명시된 원자와 결합을 그대로 PyG 그래프로 변환한다.
    if "." not in complex_smiles and "*" not in complex_smiles:
        num_atoms = mol.GetNumAtoms()

        atomic_numbers = torch.tensor(
            [atom.GetAtomicNum() for atom in mol.GetAtoms()],
            dtype=torch.long,
        )
        metal_idx_set = {atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS}

        directed_edges: dict[tuple[int, int], tuple[float, int]] = {}

        for bond in mol.GetBonds():
            begin = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()
            bond_order = float(bond.GetBondTypeAsDouble())

            is_metal_ligand_bond = int((begin in metal_idx_set) or (end in metal_idx_set))
            directed_edges[(begin, end)] = (bond_order, is_metal_ligand_bond)
            directed_edges[(end, begin)] = (bond_order, is_metal_ligand_bond)

        sorted_edges = sorted(directed_edges)

        if sorted_edges:
            edge_index = (
                torch.tensor(sorted_edges, dtype=torch.long)
                .t()
                .contiguous()
            )
            edge_attr = torch.tensor(
                [directed_edges[edge] for edge in sorted_edges],
                dtype=torch.float,
            )

            edge_type = edge_attr[:, 1].to(dtype=torch.long)

        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)
            edge_type = torch.empty((0,), dtype=torch.long)

        if full_node_features:
            atom_feature = torch.tensor(
                make_node_feature(mol),
                dtype=torch.float,
            )
        else:
            atom_feature = atomic_numbers.view(-1, 1).to(dtype=torch.float)

        # 이 분기에서는 binding/metal 개념을 사용하지 않는다.
        binding_mask = torch.zeros(num_atoms, dtype=torch.bool)
        metal_mask = torch.zeros(num_atoms, dtype=torch.bool)

        return Data(
            x=atom_feature,
            z=atomic_numbers,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_type=edge_type,
            binding_mask=binding_mask,
            metal_mask=metal_mask,
            num_binding_atoms=torch.tensor([0], dtype=torch.long),
            num_dummy_markers=torch.tensor([0], dtype=torch.long),
        )

    
########################

    metal_old_indices = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS
    ]
    if len(metal_old_indices) != 1:
        raise ValueError(
            "Each sample must contain exactly one metal atom; "
            f"found {len(metal_old_indices)} in {complex_smiles!r}."
        )
    metal_old_idx = metal_old_indices[0] #단핵체 (금속 1개)

    binding_old_indices: set[int] = set()
    dummy_count = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        dummy_count += 1
        neighbours = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() != 0]
        if not neighbours:
            raise ValueError(
                f"A '*' marker has no ligand neighbour in {complex_smiles!r}."
            )
        for neighbour_idx in neighbours:
            # if neighbour_idx == metal_old_idx:
            #     raise ValueError(
            #         "'*' must be attached to a ligand atom, not to the metal."
            #     )
            binding_old_indices.add(neighbour_idx)

    if require_binding_markers and not binding_old_indices:
        raise ValueError(
            f"No metal-binding '*' marker was found in {complex_smiles!r}."
        )

    real_old_indices = [
        atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 0
    ]
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(real_old_indices)}
    metal_idx = old_to_new[metal_old_idx]
    binding_indices = {old_to_new[idx] for idx in binding_old_indices if old_to_new[idx] != metal_idx}

    atomic_numbers = torch.tensor(
        [mol.GetAtomWithIdx(idx).GetAtomicNum() for idx in real_old_indices],
        dtype=torch.long,
    )

    # A directed edge dictionary both deduplicates edges and keeps edge
    # attributes aligned with edge_index.
    directed_edges: dict[tuple[int, int], tuple[float, int]] = {}
    for bond in mol.GetBonds():
        begin_old = bond.GetBeginAtomIdx()
        end_old = bond.GetEndAtomIdx()
        if begin_old not in old_to_new or end_old not in old_to_new:
            continue  # discard bonds involving a '*' marker
        begin = old_to_new[begin_old]
        end = old_to_new[end_old]
        is_metal_ligand_bond = int(metal_idx in (begin, end))
        bond_order = float(bond.GetBondTypeAsDouble())
        directed_edges[(begin, end)] = (bond_order, is_metal_ligand_bond)
        directed_edges[(end, begin)] = (bond_order, is_metal_ligand_bond)

    # The all-connected haptic representation: connect every marked atom to M.
    for ligand_idx in sorted(binding_indices):
        directed_edges[(metal_idx, ligand_idx)] = (1.0, EDGE_metal_ligand)
        directed_edges[(ligand_idx, metal_idx)] = (1.0, EDGE_metal_ligand)

    sorted_edges = sorted(directed_edges)
    if sorted_edges:
        edge_index = torch.tensor(sorted_edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(
            [directed_edges[edge] for edge in sorted_edges], dtype=torch.float
        )
        edge_type = edge_attr[:, 1].to(dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.float)
        edge_type = torch.empty((0,), dtype=torch.long)

    binding_mask = torch.zeros(len(real_old_indices), dtype=torch.bool)
    if binding_indices:
        binding_mask[list(binding_indices)] = True
    metal_mask = torch.zeros(len(real_old_indices), dtype=torch.bool)
    metal_mask[metal_idx] = True

    if full_node_features==True:
        atom_feature = torch.tensor(
            make_node_feature(mol, real_old_indices),
            dtype=torch.float,
        )
    else:
        atom_feature = atomic_numbers.view(-1, 1).to(dtype=torch.float)

    return Data(
        # x is retained for normal PyG compatibility --> torch.float
        # z is convenient for an embedding layer. --> nn.embding은 정수 인덱스
        # Both contain atomic number only.
        x=atom_feature,
        z=atomic_numbers,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_type=edge_type,
        binding_mask=binding_mask,
        metal_mask=metal_mask,
        num_binding_atoms=torch.tensor([len(binding_indices)], dtype=torch.long),
        num_dummy_markers=torch.tensor([dummy_count], dtype=torch.long),
    )


def combine_fragments(metal_smiles: object, ligand_smiles: Sequence[object]) -> str:
    """Join one metal and any non-empty ligand cells into a complex SMILES."""
    if pd.isna(metal_smiles):
        raise ValueError("The metal SMILES cell is empty.")
    fragments = [_normalise_metal_smiles(metal_smiles)]
    fragments.extend(
        str(value).strip()
        for value in ligand_smiles
        if not pd.isna(value) and str(value).strip()
    )
    if len(fragments) == 1:
        raise ValueError("No ligand SMILES were supplied.")
    return ".".join(fragments)


class HapticGraphDataset(Dataset):
    """CSV-backed graph dataset for HOMO/LUMO or other regression targets.

    Choose either ``complex_column`` or ``metal_column`` + ``ligand_columns``.
    Targets are standardised only when both ``target_mean`` and ``target_std``
    are provided. NaN targets are preserved for masked multi-task loss.
    """

    def __init__(
        self,
        csv_path: str | Path,
        learning: bool = True,
        *,
        use_full_node_features: bool = True,
        target_columns: Sequence[str] = ("HOMO", "LUMO"),
        complex_column: Optional[str] = None,
        metal_column: Optional[str] = None,
        ligand_columns: Optional[Sequence[str]] = None,
        target_mean: Optional[Sequence[float]] = None,
        target_std: Optional[Sequence[float]] = None,
        require_binding_markers: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.learning = learning
        self.use_full_node_features = use_full_node_features
        self.table = pd.read_csv(self.csv_path)
        self.target_columns = tuple(target_columns)
        self.complex_column = complex_column
        self.metal_column = metal_column
        self.ligand_columns = tuple(ligand_columns or ())
        self.require_binding_markers = require_binding_markers

        using_complex = complex_column is not None
        using_fragments = metal_column is not None and bool(self.ligand_columns)
        if using_complex == using_fragments:
            raise ValueError(
                "Specify exactly one input mode: complex_column, or "
                "metal_column together with ligand_columns."
            )

        required = set(self.target_columns) if self.learning else set()
        if using_complex:
            required.add(str(complex_column))
        else:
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
        if self.learning and self.target_mean is not None:
            expected = (len(self.target_columns),)
            if self.target_mean.shape != expected or self.target_std.shape != expected:
                raise ValueError(
                    f"target_mean and target_std must have shape {expected}."
                )
            if np.any(self.target_std <= 0):
                raise ValueError("Every target standard deviation must be positive.")

    def __len__(self) -> int:
        return len(self.table)

    def _complex_smiles(self, row: pd.Series) -> str:
        if self.complex_column is not None:
            value = row[self.complex_column]
            if pd.isna(value):
                raise ValueError("The complex SMILES cell is empty.")
            return str(value)
        assert self.metal_column is not None
        return combine_fragments(
            row[self.metal_column], [row[column] for column in self.ligand_columns]
        )

    def __getitem__(self, index: int) -> Data:
        row = self.table.iloc[index]
        whole_mol_smiles = self._complex_smiles(row)
        graph = build_haptic_graph(
            self.use_full_node_features,
            whole_mol_smiles,
            require_binding_markers=self.require_binding_markers,
        )
        if self.learning:
            target = row[list(self.target_columns)].to_numpy(dtype=np.float32)
            if self.target_mean is not None and self.target_std is not None:
                target = (target - self.target_mean) / self.target_std
            graph.y = torch.from_numpy(target).view(1, -1)
        else:
            graph.y = None
        graph.sample_id = torch.tensor([index], dtype=torch.long)
        return graph



import sys
from typing import Optional, Sequence
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from torch_geometric.data import InMemoryDataset, Data

# 빌드 함수가 정의되어 있다고 가정 (예시용 dummy 혹은 실제 import)
# from your_module import build_haptic_graph, combine_fragments

class HapticGraphDataset_InMemory(InMemoryDataset):
    """CPU RAM(In-Memory) 기반의 PyTorch Geometric 데이터셋.
    
    디스크 캐싱 없이 최초 1회 전체 그래프를 메모리에 빌드하여 상주시킵니다.
    시작 전 예상 RAM 소모량을 안내하고 사용자의 동의를 받습니다.
    """

    def __init__(
        self,
        csv_path: str | Path,
        learning: bool = True,
        *,
        use_full_node_features: bool = True,
        target_columns: Sequence[str] = ("HOMO", "LUMO"),
        complex_column: Optional[str] = None,
        metal_column: Optional[str] = None,
        ligand_columns: Optional[Sequence[str]] = None,
        target_mean: Optional[Sequence[float]] = None,
        target_std: Optional[Sequence[float]] = None,
        require_binding_markers: bool = True,
    ) -> None:
        
        self.csv_path = Path(csv_path)
        self.learning = learning
        self.use_full_node_features = use_full_node_features
        self.table = pd.read_csv(self.csv_path)
        self.target_columns = tuple(target_columns)
        self.complex_column = complex_column
        self.metal_column = metal_column
        self.ligand_columns = tuple(ligand_columns or ())
        self.require_binding_markers = require_binding_markers

        # --- [유효성 검사 블록] ---
        using_complex = complex_column is not None
        using_fragments = metal_column is not None and bool(self.ligand_columns)
        if using_complex == using_fragments:
            raise ValueError(
                "Specify exactly one input mode: complex_column, or "
                "metal_column together with ligand_columns."
            )

        required = set(self.target_columns) if self.learning else set()
        if using_complex:
            required.add(str(complex_column))
        else:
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
        if self.learning and self.target_mean is not None:
            expected = (len(self.target_columns),)
            if self.target_mean.shape != expected or self.target_std.shape != expected:
                raise ValueError(f"target_mean and target_std must have shape {expected}.")
            if np.any(self.target_std <= 0):
                raise ValueError("Every target standard deviation must be positive.")
        # ---------------------------

        # 1. RAM 사용량 예측 및 사용자 인터랙션 인터페이스 수행
        self._check_ram_and_confirm()

        # 2. 부모 클래스(InMemoryDataset) 초기화 진행 (경로는 불필요하므로 None 처리)
        super().__init__(root=None, transform=None, pre_transform=None)

        # 3. 그래프 전체 빌드 및 메모리 적재
        self.data, self.slices = self._build_all_graphs_in_memory()

    def _check_ram_and_confirm(self) -> None:
        """그래프당 평균 크기를 가정한 후 필요한 대략적인 RAM 크기를 체크하고 동의를 받음"""
        total_samples = len(self.table)
        
        # 일반적인 분자 그래프의 Data 객체 1개당 파이썬 오버헤드 포함 약 25KB ~ 40KB 할당량 예측 가정
        # (피처 크기가 매우 크다면 이 상수를 높여 조절할 수 있습니다)
        estimated_bytes_per_graph = 35 * 1024 
        estimated_total_bytes = total_samples * estimated_bytes_per_graph
        estimated_total_mb = estimated_total_bytes / (1024 * 1024)
        
        print("\n" + "="*50)
        print(f"   [ RAM 사용량 사전 점검 ]")
        print(f" - 대상 데이터셋: {self.csv_path.name}")
        print(f" - 전체 그래프 개수: {total_samples:,} 개")
        print(f" - 예상 필요 CPU RAM 메모리: 약 {estimated_total_mb:.2f} MB")
        print("="*50)
        
        user_input = input("위 용량의 그래프들을 RAM에 직접 로드하고 진행하시겠습니까? (y/n): ").strip().lower()
        if user_input != 'y':
            print("작업이 사용자에 의해 취소되었습니다. 프로그램을 종료합니다.")
            sys.exit(0)
        print("작업 승인됨. 그래프 메모리 빌드를 진행합니다...\n")

    def _build_all_graphs_in_memory(self):
        """전체 데이터를 리스트로 빌드한 후 InMemoryDataset 포맷으로 변환"""
        data_list = []
        
        for index in tqdm(range(len(self.table)), desc=f"Loading {self.csv_path.name} to RAM"):
            graph = self._build_single_graph(index)
            data_list.append(graph)
            
        # PyG InMemoryDataset의 핵심: 리스트를 하나의 커다란 텐서 메모리 덩어리와 슬라이스 딕셔너리로 압축
        return self.collate(data_list)

    def _complex_smiles(self, row: pd.Series) -> str:
        if self.complex_column is not None:
            value = row[self.complex_column]
            if pd.isna(value):
                raise ValueError("The complex SMILES cell is empty.")
            return str(value)
        assert self.metal_column is not None
        return combine_fragments(row[self.metal_column], [row[column] for column in self.ligand_columns])

    def _build_single_graph(self, index: int) -> Data:
        """SMILES로부터 그래프 객체를 만드는 기존 로직 동일"""
        row = self.table.iloc[index]
        whole_mol_smiles = self._complex_smiles(row)
        graph = build_haptic_graph(
            self.use_full_node_features,
            whole_mol_smiles,
            require_binding_markers=self.require_binding_markers,
        )
        if self.learning:
            target = row[list(self.target_columns)].to_numpy(dtype=np.float32)
            if self.target_mean is not None and self.target_std is not None:
                target = (target - self.target_mean) / self.target_std
            graph.y = torch.from_numpy(target).view(1, -1)
        else:
            graph.y = None
        graph.sample_id = torch.tensor([index], dtype=torch.long)
        return graph



class HapticGraphDataset_graph_to_disk(Dataset):
    """하드디스크(Disk-cached) 기반의 PyTorch Geometric 데이터셋.
    
    최초 1회만 그래프를 생성하여 지정된 디렉토리에 저장하고,
    그 이후부터는 이미 생성된 파일을 디스크에서 로드하여 메모리 부담을 없앱니다.
    """

    def __init__(
        self,
        csv_path: str | Path,
        cache_dir: str | Path,  #  그래프 파일들을 저장할 하드디스크 경로 추가
        learning : bool = True,
        *,
        use_full_node_features: bool = True,
        target_columns: Sequence[str] = ("HOMO", "LUMO"),
        complex_column: Optional[str] = None,
        metal_column: Optional[str] = None,
        ligand_columns: Optional[Sequence[str]] = None,
        target_mean: Optional[Sequence[float]] = None,
        target_std: Optional[Sequence[float]] = None,
        require_binding_markers: bool = True,
    ) -> None:
        # 상위 클래스(Dataset) 초기화는 root 경로를 인자로 받지만, 여기선 간단히 래핑합니다.
        super().__init__()
        
        self.csv_path = Path(csv_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True) # 저장할 폴더 생성
        self.learning = learning
        
        self.use_full_node_features = use_full_node_features
        self.table = pd.read_csv(self.csv_path)
        self.target_columns = tuple(target_columns)
        self.complex_column = complex_column
        self.metal_column = metal_column
        self.ligand_columns = tuple(ligand_columns or ())
        self.require_binding_markers = require_binding_markers

        using_complex = complex_column is not None
        using_fragments = metal_column is not None and bool(self.ligand_columns)
        if using_complex == using_fragments:
            raise ValueError(
                "Specify exactly one input mode: complex_column, or "
                "metal_column together with ligand_columns."
            )

        required = set(self.target_columns) if self.learning else set()
        if using_complex:
            required.add(str(complex_column))
        else:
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
        if self.learning and self.target_mean is not None:
            expected = (len(self.target_columns),)
            if self.target_mean.shape != expected or self.target_std.shape != expected:
                raise ValueError(
                    f"target_mean and target_std must have shape {expected}."
                )
            if np.any(self.target_std <= 0):
                raise ValueError("Every target standard deviation must be positive.")

        #  [핵심] 최초 실행 시에만 디스크에 그래프를 모두 빌드 및 저장합니다.
        self._pre_process_and_save()

    def __len__(self) -> int:
        return len(self.table)

    def _get_cache_path(self, index: int) -> Path:
        """각 데이터별 고유한 파일 경로를 반환합니다."""
        return self.cache_dir / f"graph_{index}.pt"

    def _pre_process_and_save(self) -> None:
        """2. 중복 루프를 제거하고 단일 루프 안에서 tqdm으로 효율적인 캐싱 진행"""
        print(f"[{self.csv_path.name}] 디스크 캐시 상태 확인 및 그래프 생성 중...")
        
        # 전체 데이터 중 몇 개나 새로 만들어야 하는지 수치 추적용
        created_count = 0
        
        for index in tqdm(range(len(self.table)), desc=f"Caching {self.csv_path.name}"):
            path = self._get_cache_path(index)
            
            # 디스크에 파일이 없는 경우에만 새로 만들어서 저장
            if not path.exists():
                graph = self._build_single_graph(index)
                torch.save(graph, path)
                created_count += 1
                
        if created_count == 0:
            print(f"[{self.csv_path.name}] 모든 캐시 파일이 이미 디스크에 존재합니다. 변환을 건너넙니다.")
        else:
            print(f"[{self.csv_path.name}] 총 {created_count}개의 새로운 그래프를 생성하여 디스크에 저장 완료!")

    def _complex_smiles(self, row: pd.Series) -> str:
        if self.complex_column is not None:
            value = row[self.complex_column]
            if pd.isna(value):
                raise ValueError("The complex SMILES cell is empty.")
            return str(value)
        assert self.metal_column is not None
        return combine_fragments(row[self.metal_column], [row[column] for column in self.ligand_columns])

    def _build_single_graph(self, index: int) -> Data:
        """SMILES로부터 그래프 객체를 만드는 기존 로직"""
        row = self.table.iloc[index]
        whole_mol_smiles = self._complex_smiles(row)
        graph = build_haptic_graph(
            self.use_full_node_features,
            whole_mol_smiles,
            require_binding_markers=self.require_binding_markers,
        )
        if self.learning:
            target = row[list(self.target_columns)].to_numpy(dtype=np.float32)
            if self.target_mean is not None and self.target_std is not None:
                target = (target - self.target_mean) / self.target_std
            graph.y = torch.from_numpy(target).view(1, -1)
        else:
            graph.y = None
        graph.sample_id = torch.tensor([index], dtype=torch.long)
        return graph

    def __getitem__(self, index: int) -> Data:
        """DataLoader가 데이터를 요청할 때 디스크에서 해당 파일 하나만 슥 읽어서 반환합니다."""
        path = self._get_cache_path(index)
        graph = torch.load(path, weights_only=False) # 디스크에서 로드
        return graph



import os
from concurrent.futures import ProcessPoolExecutor, as_completed


class HapticGraphDataset_graph_to_disk_multicore(Dataset):
    """하드디스크(낱개 저장) 기반의 멀티코어 병렬 처리 PyTorch Geometric 데이터셋.
    
    각 데이터(분자)마다 1개의 독립된 .pt 파일을 생성합니다.
    초기 캐싱 경로를 연산 노드의 /scratch 디스크로 지정하고 폴더를 열지 않으면 렉이 없습니다.
    학습 시 DataLoader의 멀티코어(num_workers > 0)를 최대 전력으로 쓸 수 있어 GPU 가동률이 극대화됩니다.
    """

    def __init__(
        self,
        csv_path: str | Path,
        cache_dir: str | Path,
        learning: bool = True,    
        *,
        num_workers: Optional[int] = None, # 사용할 CPU 코어 개수
        use_full_node_features: bool = True,
        target_columns: Sequence[str] = ("HOMO", "LUMO"),
        complex_column: Optional[str] = None,
        metal_column: Optional[str] = None,
        ligand_columns: Optional[Sequence[str]] = None,
        target_mean: Optional[Sequence[float]] = None,
        target_std: Optional[Sequence[float]] = None,
        require_binding_markers: bool = True,
    ) -> None:
        super().__init__()
        
        self.csv_path = Path(csv_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.learning = learning
        
        # 💡 연산 노드 코어 수에 맞춘 CPU 워커 개수 정의
        self.num_workers = num_workers if num_workers is not None else max(1, os.cpu_count() - 5)
        
        self.use_full_node_features = use_full_node_features
        self.table = pd.read_csv(self.csv_path)
        self.target_columns = tuple(target_columns)
        self.complex_column = complex_column
        self.metal_column = metal_column
        self.ligand_columns = tuple(ligand_columns or ())
        self.require_binding_markers = require_binding_markers

        # --- [예외 처리 및 컬럼 검증 로직] ---
        using_complex = complex_column is not None
        using_fragments = metal_column is not None and bool(self.ligand_columns)
        if using_complex == using_fragments:
            raise ValueError("Specify exactly one input mode.")
            
        required = set(self.target_columns) if self.learning else set()
        if using_complex:
            required.add(str(complex_column))
        else:
            required.add(str(metal_column))
            required.update(self.ligand_columns)
        missing = required.difference(self.table.columns)
        if missing:
            raise KeyError(f"CSV columns are missing: {sorted(missing)}")

        if (target_mean is None) != (target_std is None):
            raise ValueError("target_mean and target_std must be supplied together.")
        self.target_mean = None if target_mean is None else np.asarray(target_mean, dtype=np.float32)
        self.target_std = None if target_std is None else np.asarray(target_std, dtype=np.float32)
        
        if self.learning and self.target_mean is not None:
            expected = (len(self.target_columns),)
            if self.target_mean.shape != expected or self.target_std.shape != expected:
                raise ValueError(f"target_mean and target_std must have shape {expected}.")
            if np.any(self.target_std <= 0):
                raise ValueError("Every target standard deviation must be positive.")
        # ----------------------------------------------------

        # 최초 실행 시에만 멀티코어로 디스크에 개별 그래프 파일을 전량 빌드 및 저장합니다.
        self._pre_process_and_save()

    def __len__(self) -> int:
        return len(self.table)

    def _get_cache_path(self, index: int) -> Path:
        """각 데이터별 고유한 개별 파일 경로를 반환합니다."""
        return self.cache_dir / f"graph_{index}.pt"

    def _pre_process_and_save(self) -> None:
        """데이터셋을 만 개 단위 구역으로 쪼개서 누락된 낱개 파일들을 멀티코어로 생성합니다."""
        total_samples = len(self.table)
        batch_job_size = 10000
        total_jobs = (total_samples + batch_job_size - 1) // batch_job_size

        missing_count = 0
        jobs_to_run = []
        
        for job_idx in range(total_jobs):
            start_idx = job_idx * batch_job_size
            end_idx = min(start_idx + batch_job_size, total_samples)
            
            missing_indices_in_job = []
            for idx in range(start_idx, end_idx):
                if not self._get_cache_path(idx).exists():
                    missing_indices_in_job.append(idx)
            
            if missing_indices_in_job:
                missing_count += len(missing_indices_in_job)
                jobs_to_run.append((job_idx, start_idx, missing_indices_in_job))

        if missing_count == 0:
            print(f"[{self.csv_path.name}] 모든 개별 캐시 파일이 이미 디스크에 존재합니다. 변환을 건너넙니다.")
            return

        print(f"[{self.csv_path.name}] 총 {missing_count}개의 새로운 개별 그래프를 생성합니다... (Workers: {self.num_workers})")
        
        futures = {}
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            for job_idx, start_idx, missing_indices in jobs_to_run:
                end_idx = start_idx + batch_job_size
                sub_table = self.table.iloc[start_idx:min(end_idx, total_samples)]
                
                # 💡 워커 함수 배포 시 learning 옵션 및 인자들 토스
                job = executor.submit(
                    _worker_build_individual_files,
                    sub_table=sub_table,
                    start_idx=start_idx,
                    missing_indices=missing_indices,
                    cache_dir=self.cache_dir,
                    learning=self.learning,     # 👈 대입 완료
                    use_full_node_features=self.use_full_node_features,
                    target_columns=self.target_columns,
                    complex_column=self.complex_column,
                    metal_column=self.metal_column,
                    ligand_columns=self.ligand_columns,
                    target_mean=self.target_mean,
                    target_std=self.target_std,
                    require_binding_markers=self.require_binding_markers
                )
                futures[job] = job_idx

            for future in tqdm(as_completed(futures), total=len(futures), desc="Parallel Individual Caching"):
                job_idx = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"\n[Error] 구역 {job_idx}의 낱개 파일 생성 중 자식 코어에서 에러 발생: {e}")
                    raise e
            
        print(f"[{self.csv_path.name}] 개별 파일 디스크 캐싱 완료!")

    def __getitem__(self, index: int):
        """DataLoader가 요청할 때 디스크에서 해당 인덱스의 낱개 파일 딱 하나만 슥 읽어서 바로 반환합니다."""
        path = self._get_cache_path(index)
        graph = torch.load(path, weights_only=False)
        return graph


# --- 💡 멀티프로세싱 최상위 워커 함수 (클래스 바깥에 독립된 전역 상태로 존재) ---
def _worker_build_individual_files(
    sub_table: pd.DataFrame,
    start_idx: int,
    missing_indices: list,
    cache_dir: Path,
    learning: bool,                     # 💡 learning 옵션 추가
    use_full_node_features: bool,
    target_columns: tuple,
    complex_column: Optional[str],
    metal_column: Optional[str],
    ligand_columns: tuple,
    target_mean: Optional[np.ndarray],
    target_std: Optional[np.ndarray],
    require_binding_markers: bool,
):
    # 상위 스크립트나 외부 모듈에서 combine_fragments, build_haptic_graph를 정상 임포트했다고 가정합니다.
    # (필요시 자식 프로세스 내부에서 경로 설정을 다시 수행할 수 있습니다.)
    
    # 헬퍼 함수: 분자 fragment를 결합하거나 통짜 구조 파싱
    def _get_smiles(row: pd.Series) -> str:
        if complex_column is not None:
            value = row[complex_column]
            if pd.isna(value):
                raise ValueError("The complex SMILES cell is empty.")
            return str(value)
        assert metal_column is not None
        return combine_fragments(row[metal_column], [row[col] for col in ligand_columns])

    # 구역 내 결손된 인덱스만 루프 돌며 파일 생성
    for idx in missing_indices:
        # sub_table 내에서의 상대적 위치 계산
        local_idx = idx - start_idx
        row = sub_table.iloc[local_idx]
        
        whole_mol_smiles = _get_smiles(row)
        graph = build_haptic_graph(
            use_full_node_features,
            whole_mol_smiles,
            require_binding_markers=require_binding_markers,
        )
        
        # 💡 learning 옵션에 따른 타겟값 분기 처리
        if learning:
            target = row[list(target_columns)].to_numpy(dtype=np.float32)
            if target_mean is not None and target_std is not None:
                target = (target - target_mean) / target_std
            graph.y = torch.from_numpy(target).view(1, -1)
        else:
            graph.y = None
            
        graph.sample_id = torch.tensor([idx], dtype=torch.long)
        
        # 파일 저장
        save_path = cache_dir / f"graph_{idx}.pt"
        torch.save(graph, save_path)




def target_statistics(
    csv_path: str | Path,
    target_columns: Sequence[str] = ("HOMO", "LUMO"),
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate NaN-safe training-set statistics for reuse by every split."""
    values = pd.read_csv(csv_path, usecols=list(target_columns)).to_numpy(
        dtype=np.float32
    )
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)
    if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Targets must each contain finite values with non-zero spread.")
    return mean.astype(np.float32), std.astype(np.float32)
