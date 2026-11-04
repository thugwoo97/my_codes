import io
import json
import re
import tarfile
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from tqdm import tqdm
# 🌟 상단에 concurrent.futures 관련 함수를 완벽하게 import 해둡니다.
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from datetime import datetime



# RDKit 경고 차단
RDLogger.DisableLog('rdApp.*')

def contains_metal(smiles):
    metal_atomic_numbers = [
        3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        31, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
        55, 56, 57, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82,
        87, 88, 89, 90, 91, 92, 93, 94
    ]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return True
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in metal_atomic_numbers:
            return True
    return False


def clean_lumo_value(lumo_val):
    if isinstance(lumo_val, (int, float)):
        return float(lumo_val)
    if isinstance(lumo_val, str):
        match = re.search(r"[-+]?\d*\.\d+|\d+", lumo_val)
        if match:
            return float(match.group())
    return None

def check_molecule_validity(smiles_str):
    """
    SMILES 문자열을 분석하여 필터링 여부를 판단합니다.
    Returns:
        - True: 정상적인 유기 분자 (저장 대상)
        - False: 라디칼, 단원자 기체, 혹은 수소 분자 등 (제외 대상)
    """
    try:
        mol = Chem.MolFromSmiles(smiles_str)
        if not mol:
            return False
            
        # 1. 단원자 분자 및 너무 작은 분자 제외 (예: [He], [H][H])
        # GetNumHeavyAtoms(): 수소를 제외한 탄소(C), 질소(N), 산소(O) 등의 개수
        # 일반적인 유기 소재/약물 분자라면 최소 2~3개 이상의 중원자를 가집니다.
        if mol.GetNumHeavyAtoms() < 2: 
            return False
            
        # 2. 라디칼(홀전자) 분자 제외
        num_radical_electrons = sum([atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()])
        if num_radical_electrons > 0:
            return False
            
        return True # 모든 조건을 통과하면 정상 분자
        
    except Exception:
        return False

# Worker 함수: 하나의 내부 tar.gz 바이너리 데이터를 받아서 병렬로 내부 JSON들을 파싱함
def process_inner_tar(tar_bytes):
    local_results = []
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as inner_tar:
            while True:
                inner_member = inner_tar.next()
                if inner_member is None:
                    break
                if inner_member.isfile() and inner_member.name.endswith('.json'):
                    inner_file = inner_tar.extractfile(inner_member)
                    if inner_file is not None:
                        try:
                            content = inner_file.read().decode('utf-8')
                            data = json.loads(content)
                            
                            props = data.get('properties', {})
                            energy = props.get('energy', {})
                            alpha = energy.get('alpha', {})
                            beta = energy.get('beta', {})
                            
                            if props.get('charge') == 0 and props.get('multiplicity') == 1:
                                if (alpha.get('homo') == beta.get('homo')) and (alpha.get('gap') == beta.get('gap')):
                                    smiles = data.get('smiles')
                                    
                                    # 기존 기본 조건 검사
                                    if smiles and not '.' in smiles and not contains_metal(smiles):
                                        
                                        # 🌟 보강된 RDKit 종합 유효성 검사 적용
                                        if not check_molecule_validity(smiles):
                                            continue
                                            
                                        local_results.append({
                                            'smiles': smiles,
                                            'homo': alpha.get('homo'),
                                            'lumo': clean_lumo_value(alpha.get('lumo')),
                                            'total_E': energy.get('total'),
                                            'molecular_mass': props.get('molecular mass')
                                        })
                        except Exception:
                            continue
    except Exception:
        pass
    return local_results



def to_canonical(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is not None:
        # 입체 정보(Isomeric)를 유지한 채 표기법을 통일하려면 정석대로 구합니다.
        return Chem.MolToSmiles(mol)



if __name__ == "__main__":
    tar_path = "/home/1team/swdj/1_Work/public_data/Pubchem2017/pubchemqc_jcim2017_jsons.10150017a15274edd1e5ed06ad5831de.tar.gz"
    total_outer_files = 2935
    
    # 사용할 CPU 개수 지정 (서버 전체 코어 중 2개 여유 공간 확보)
    num_cores = max(1, multiprocessing.cpu_count() - 5)
    print(f"⚙️ 사용할 CPU 코어 개수: {num_cores}개")
    print("🚀 .next() 스트리밍 기반 병렬 데이터 수집 시작...")

    collected_data = []
    
    # max_workers 개수만큼 계산 큐 제어 (메모리 부족 OOM 방지 대기 버퍼 설정)
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = {}
        
        with tarfile.open(tar_path, "r:gz") as outer_tar:
            with tqdm(total=total_outer_files, desc="⚡ 병렬 처리 진행률", unit="file") as pbar:
                
                while True:
                    outer_member = outer_tar.next()  # 고속 .next() 스트리밍 방식 유지
                    if outer_member is None:
                        break
                        
                    if outer_member.isfile() and outer_member.name.endswith('.tar.gz'):
                        outer_file = outer_tar.extractfile(outer_member)
                        if outer_file is not None:
                            tar_bytes = outer_file.read()
                            
                            # 비동기로 CPU 풀에 태스크 제출
                            future = executor.submit(process_inner_tar, tar_bytes)
                            futures[future] = outer_member.name
                            
                            # 대기열 버퍼가 코어 수의 2배를 넘어가면 락을 걸고 결과 수집 후 메모리 비우기
                            if len(futures) >= num_cores * 2:
                                done_future = next(as_completed(futures))
                                res = done_future.result()
                                if res:
                                    collected_data.extend(res)
                                del futures[done_future]
                                pbar.update(1)
                                pbar.set_postfix(collected=f"{len(collected_data)}")

                # 루프가 끝나고 버퍼에 남아있는 잔여 비동기 작업 결과 취합
                for future in as_completed(futures):
                    res = future.result()
                    if res:
                        collected_data.extend(res)
                    pbar.update(1)
                    pbar.set_postfix(collected=f"{len(collected_data)}")

    print("\n📊 데이터 수집 완료! 데이터프레임 변환 및 정제 시작...")
    df = pd.DataFrame(collected_data)
    
    if not df.empty:
        # 🌟 1. 멀티프로세싱 기반 고속 Canonical SMILES 변환
        print(f"🧪 RDKit Canonical SMILES 병렬 변환 중... (사용 코어: {num_cores}개)")
        


        # 멀티프로세싱 Pool 가동 (tqdm으로 전체 진행률 모니터링)
        smiles_list = df['smiles'].tolist()
        with multiprocessing.Pool(processes=num_cores) as pool:
            canonical_smiles_list = list(tqdm(
                pool.imap(to_canonical, smiles_list, chunksize=1000), 
                total=len(smiles_list), 
                desc="🧪 변환 진행률",
                unit="mol"
            ))
        
        # 결과를 데이터프레임에 새 컬럼으로 주입
        df['smiles'] = canonical_smiles_list

        # 🌟 2. 중복 제거
        print("🧹 동일 분자(Canonical SMILES)에 대해 가장 안정한 구조(Lowest Total Energy) 매핑 정제 중...")
        df_sorted = df.sort_values(by='total_E', ascending=True)
        df_final = df_sorted.drop_duplicates(subset=['smiles'], keep='first')
        
        print(f"✅ 정제 완료! 최종 고유 분자 개수: {len(df_final)}개")
        
        # 파일 저장
        # 1. 현재 날짜와 시간 가져오기 (포맷: 연도월일_시분초 -> 예: 20261103_091832)
        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_path = f'/home/1team/swdj/1_Work/public_data/Pubchem2017/pubchemQC2017_min_totalE_{current_time}.csv'
        df_final.to_csv(output_path, index=False)
        print(f"💾 '{output_path}' 저장이 완료되었습니다.")
    else:
        print("❌ 조건에 맞는 수집된 데이터가 없어 정제를 수행하지 않습니다.")




    
