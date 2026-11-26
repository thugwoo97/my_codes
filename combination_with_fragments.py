

import os
import itertools
import csv
import multiprocessing as mp

from rdkit import Chem, RDLogger
from tqdm import tqdm

RDLogger.DisableLog('rdApp.warning')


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
        *range(39, 52),       # Y(39) ~ Te(52) -> Zr(40, 전이금속) 포함
        55, 56, 
        *range(57, 85),       # La(57) ~ Po(84) -> Hf(72, 전이금속) 포함
        87, 88, 
        *range(89, 113),
    }
)





# ============================================================
# 1. SMILES 편집 함수
# ============================================================

def mark_dummy_neighbor_atommap(smiles, atommap_num=777):
    """
    SMILES의 모든 dummy atom(*)을 찾아
    이웃 원자의 AtomMapNum을 777로 설정한다.
    """
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            for neighbor in atom.GetNeighbors():
                neighbor.SetAtomMapNum(atommap_num)

    return Chem.MolToSmiles(mol, canonical=True)


def mark_metalcore_atommap(smiles, atommap_num=777):
    """
    SMILES의 모든 dummy atom(*)을 찾아
    이웃 원자의 AtomMapNum을 777로 설정한다.
    """
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS:
            atom.SetAtomMapNum(atommap_num)

    return Chem.MolToSmiles(mol, canonical=True)


'''
def mark_metal_neighbor_atommap_for_chelate_type(smiles, atommap_num=777):
    """
    SMILES의 중심금속을 찾아
    이웃 원자의 AtomMapNum을 777로 설정한다.

    현재 설정된 코어들은 중심 원자 중심으로 대칭이므로 어디든 하나만 777표기하면 된다
    """
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS:
            for neighbor in atom.GetNeighbors():
                neighbor.SetAtomMapNum(atommap_num)
                return Chem.MolToSmiles(mol, canonical=True)

    return Chem.MolToSmiles(mol, canonical=True)

'''





# ============================================================
# 2. Multiprocessing 워커 함수
# ============================================================

_core_mol = None
_mol_cache = None
_edited_mol_cache = None
_target_slot_idx = None


def _init_worker(core_smiles, frag_pools, edited_smiles_map, target_slot_idx):
    global _core_mol, _mol_cache, _edited_mol_cache, _target_slot_idx

    _core_mol = Chem.MolFromSmiles(core_smiles)
    _target_slot_idx = target_slot_idx

    unique_smis = set(
        itertools.chain.from_iterable(frag_pools.values())
    )

    # 원본 fragment 캐시
    _mol_cache = {
        s: Chem.MolFromSmiles(s)
        for s in unique_smis
    }

    # 777 적용 fragment 캐시
    _edited_mol_cache = {
        s: Chem.MolFromSmiles(edited_smi)
        for s, edited_smi in edited_smiles_map.items()
    }


def _process_combo(rl_fragment_combo):
    core = Chem.Mol(_core_mol)

    substituents = []

    for i, s in enumerate(rl_fragment_combo):

        if i == _target_slot_idx:
            frag = Chem.Mol(_edited_mol_cache[s])
        else:
            frag = Chem.Mol(_mol_cache[s])

        substituents.append(frag)

    unique_idx = 100

    core_dummies = [
        at for at in core.GetAtoms()
        if at.GetAtomicNum() == 0
    ]

    for i, frag in enumerate(substituents):
        if i < len(core_dummies):
            core_dummies[i].SetAtomMapNum(unique_idx)

            frag_dummies = [
                at for at in frag.GetAtoms()
                if at.GetAtomicNum() == 0
            ]

            if frag_dummies:
                frag_dummies[0].SetAtomMapNum(unique_idx)

            unique_idx += 1

    combined = core

    for frag in substituents:
        combined = Chem.CombineMols(combined, frag)

    try:
        zipped_mol = Chem.molzip(combined)

        gen_smi = Chem.MolToSmiles(
            zipped_mol,
            canonical=True
        )

        # 최종 SMILES와 사용된 fragment 조합 반환
        return gen_smi, rl_fragment_combo

    except Exception as e:
        print("\n[에러 발생 추적]")
        print(" - Core SMILES:", Chem.MolToSmiles(_core_mol))
        print(" - Core dummies 수:", len(core_dummies))
        print(" - Sub 수:", len(substituents))
        print(" - Combined SMILES:", Chem.MolToSmiles(combined))
        raise e


# ============================================================
# 3. 조합 생성 및 중복 필터링
# ============================================================

def _unique_combo_generator(
    rl_pool_combo,
    max_unique_frags=2,
    dedup=True,
    target_slot_idx=None,
    edited_smiles_map=None,
    canonical_smiles_map=None
):
    """
    1. 원본 기준 fragment 종류가 max_unique_frags 초과 시 제외
    2. 선택된 슬롯에 777을 적용한 SMILES 기준 중복 제거
    3. 조합의 순서는 무시
    """

    seen_hashes = set() if dedup else None

    for combo in itertools.product(*rl_pool_combo):

        # 조건 1: 원본 fragment 종류 개수 제한
        if len(set(combo)) > max_unique_frags:
            continue

        # 조건 2: 777 적용 후 중복 검사
        if dedup:

            edited_combo = tuple(
                edited_smiles_map[s]
                if i == target_slot_idx
                else canonical_smiles_map[s]
                for i, s in enumerate(combo)
            )

            # 순서 무관 중복 검사
            combo_hash = tuple(sorted(edited_combo))

            if combo_hash in seen_hashes:
                continue

            seen_hashes.add(combo_hash)

        # 워커에는 원본 SMILES 조합 전달
        yield combo


# ============================================================
# 4. 메인 분자 생성 함수
# ============================================================

def generate_combinatorial_library(
    slot_df,
    R_df,
    L_df,
    df_metal_R,
    option="other",
    output_dir="/home/1team/swdj/1_Work/MOR/combinatorial_library/generated_molecules_parts/gen_v2",
):
    """
    option:
        R_BDE       : 첫 번째 R 슬롯에만 777 적용
        L_BDE       : 첫 번째 L 슬롯에만 777 적용
        metal_R_BDE : 첫 번째 metal_R 슬롯에만 777 적용
        other       : 777 적용하지 않음

    CSV output:
        Core, SMILES, frag1, frag2, frag3, ...

    각 fragment는 실제 분자 생성에 사용된
    AtomMapNum 777 적용 상태를 유지하여 저장한다.
    """

    # --------------------------------------------------------
    # 옵션 및 fragment pool 설정
    # --------------------------------------------------------

    option_to_pool_key = {
        "R_BDE": 1,
        "L_BDE": 2,
        "metal_R_BDE": 4,
        "other": None,
    }

    if option not in option_to_pool_key:
        raise ValueError(
            f"Invalid option: {option}. "
            f"Choose from {list(option_to_pool_key.keys())}"
        )

    target_pool_key = option_to_pool_key[option]

    fragment_pool_manager = {
        1: list(R_df['SMILES']),
        2: list(L_df['SMILES']),
        4: list(df_metal_R['SMILES']),
    }

    # 전체 fragment의 canonical SMILES 준비
    unique_smis = set(
        itertools.chain.from_iterable(fragment_pool_manager.values())
    )

    canonical_smiles_map = {
        s: Chem.MolToSmiles(
            Chem.MolFromSmiles(s),
            canonical=True
        )
        for s in unique_smis
    }

    # 선택된 pool의 fragment만 미리 777 적용
    edited_smiles_map = {}

    if target_pool_key is not None:
        target_smis = set(
            fragment_pool_manager[target_pool_key]
        )

        edited_smiles_map = {
            s: mark_dummy_neighbor_atommap(s)
            for s in target_smis
        }

    # --------------------------------------------------------
    # 최대 fragment 개수 및 CSV 컬럼 설정
    # --------------------------------------------------------

    max_fragments = max(
        (
            sum(
                at.GetAtomicNum() == 0
                for at in Chem.MolFromSmiles(smi).GetAtoms()
            )
            for smi in slot_df["SMILES"]
        ),
        default=0
    )

    csv_columns = ["Core", "SMILES"] + [
        f"frag{i + 1}"
        for i in range(max_fragments)
    ]

    # --------------------------------------------------------
    # CSV 분할 저장 설정
    # --------------------------------------------------------

    os.makedirs(output_dir, exist_ok=True)

    MAX_ROWS_PER_FILE = 10_000_000
    BUFFER_SIZE = 100_000

    file_part_idx = 1
    current_file_rows = 0
    total_generated_rows = 0

    def _open_new_part_file(part_idx):
        filepath = os.path.join(
            output_dir,
            f"generated_molecules_part_{part_idx:03d}.csv"
        )

        f = open(
            filepath,
            mode="w",
            newline="",
            encoding="utf-8"
        )

        writer = csv.writer(f)
        writer.writerow(csv_columns)

        return f, writer, filepath

    current_file, writer, current_path = (
        _open_new_part_file(file_part_idx)
    )

    print(f"저장 시작: {current_path}")
    print(f"선택 옵션: {option}")
    print(f"최대 fragment 개수: {max_fragments}")
    print(f"저장 컬럼: {csv_columns}")

    # --------------------------------------------------------
    # 메인 병렬 생성 루프
    # --------------------------------------------------------

    num_cores = max(1, mp.cpu_count() - 2)
    batch_buffer = []

    try:
        for row in slot_df[
            ['fragment', 'SMILES']
        ].itertuples(index=False):

            core_type = row.fragment
            smi = row.SMILES

            mol = Chem.MolFromSmiles(smi)

            rl_type_combo = [
                at.GetAtomMapNum()
                for at in mol.GetAtoms()
                if at.GetAtomicNum() == 0
            ]

            rl_pool_combo = [
                fragment_pool_manager[i]
                for i in rl_type_combo
            ]

            # --------------------------------------------
            # 777 적용 대상 슬롯 지정
            # 동일 종류의 슬롯이 여러 개여도 첫 번째만 선택
            # --------------------------------------------

            target_slot_idx = None

            if target_pool_key is not None:
                if target_pool_key in rl_type_combo:
                    target_slot_idx = rl_type_combo.index(
                        target_pool_key
                    )

            # 모든 Core에서 중복 제거 수행 (chelate 제외)
            use_dedup = 'chelate' not in str(core_type).lower()

            combo_stream = _unique_combo_generator(
                rl_pool_combo,
                max_unique_frags=2,
                dedup=use_dedup,
                target_slot_idx=target_slot_idx,
                edited_smiles_map=edited_smiles_map,
                canonical_smiles_map=canonical_smiles_map
            )

            with mp.Pool(
                processes=num_cores,
                initializer=_init_worker,
                initargs=(
                    smi,
                    fragment_pool_manager,
                    edited_smiles_map,
                    target_slot_idx
                )
            ) as pool:

                for gen_smi, fragment_combo in tqdm(
                    pool.imap_unordered(
                        _process_combo,
                        combo_stream,
                        chunksize=100
                    ),
                    desc=f"Core [{core_type}] (dedup={use_dedup})"
                ):

                    # ----------------------------------------
                    # 실제 777 적용 상태에 맞춰 fragment 저장
                    # 선택된 슬롯에만 777 적용
                    # ----------------------------------------

                    fragment_smis = [
                        edited_smiles_map[s]
                        if i == target_slot_idx
                        else canonical_smiles_map[s]
                        for i, s in enumerate(fragment_combo)
                    ]

                    # 부족한 fragment 컬럼은 빈칸으로 채움
                    fragment_smis += [""] * (
                        max_fragments - len(fragment_smis)
                    )

                    # Core, 최종 SMILES, 개별 fragment 저장
                    batch_buffer.append(
                        (core_type, gen_smi, *fragment_smis)
                    )

                    # 10만 개마다 디스크 기록
                    if len(batch_buffer) >= BUFFER_SIZE:

                        writer.writerows(batch_buffer)

                        current_file_rows += len(batch_buffer)
                        total_generated_rows += len(batch_buffer)

                        batch_buffer.clear()

                        # 1,000만 개 도달 시 파일 분할
                        if current_file_rows >= MAX_ROWS_PER_FILE:

                            current_file.close()

                            file_part_idx += 1
                            current_file_rows = 0

                            current_file, writer, current_path = (
                                _open_new_part_file(file_part_idx)
                            )

                            print(
                                f"\n[파일 분할] 1,000만 개 도달 "
                                f"-> 새 파일 저장 시작: {current_path}"
                            )

        # ----------------------------------------------------
        # 마지막 버퍼 저장
        # ----------------------------------------------------

        if batch_buffer:
            writer.writerows(batch_buffer)

            total_generated_rows += len(batch_buffer)
            batch_buffer.clear()

    finally:
        if not current_file.closed:
            current_file.close()

    print(
        f"\n모든 작업 완료! 총 {total_generated_rows:,}개 분자가 "
        f"{file_part_idx}개 파일로 저장되었습니다."
    )














