# ipynb 파일로 옮겨서 사용 추천


import time
import requests
from bs4 import BeautifulSoup
import pandas as pd
from tqdm import tqdm




def fetch_page(BASE_URL, headers, page):
    if page == 1:
        resp = requests.get(BASE_URL, headers=headers, timeout=10, verify = False)
    else:
        resp = requests.get(BASE_URL, headers=headers, params={"page": page}, timeout=10, verify = False)

    resp.raise_for_status()
    return resp.text


def parse_page(html):
    soup = BeautifulSoup(html, "html.parser")    

    products = soup.find_all("div", class_="media-body")
    rows = []

    for prod in products:
        # 1. IUPAC 이름
        h3 = prod.find("h3", class_="media-heading")
        if not h3:
            continue

        a_tag = h3.find("a")
        if not a_tag:
            continue

        iupac = a_tag.get_text(strip=True)
        url = a_tag.get("href")

        # 2. Boiling/Flash 포함 UL 찾기
        boiling = None
        flash = None

        uls = prod.find_all("ul", class_="list-unstyled")

        for ul in uls:
            texts = ul.get_text()
            if "Boiling Point" not in texts and "Flash Point" not in texts:
                continue   # 내가 원하는 property UL이 아님

            for li in ul.find_all("li", class_="font-grey"):
                text = li.get_text(strip=True)
                if text.startswith('Density'):
                    density = text.split(':',1)[1].strip()
                elif text.startswith("Boiling Point"):
                    boiling = text.split(":", 1)[1].strip()
                elif text.startswith("Melting Point"):
                    melting = text.split(':',1)[1].strip()
                elif text.startswith("Flash Point"):
                    flash = text.split(":", 1)[1].strip()

            break  # 원하는 UL은 1개뿐

        rows.append({
            "Chemicals": iupac,
            "more detail_url" : "https://www.chemsrc.com" + url,
            "Density" : density,
            "Boiling_Point": boiling,
            "Melting_Point": melting,
            "Flash_Point": flash
        })

    return rows


URL = 'https://www.chemsrc.com/en/Catg/134.html'

# 접속 위장 : 크롤러가 아닌 정상적 크롬 브라우저 처럼 보이도록 바꿔주는것
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36"
}


all_rows = []

for page in tqdm(range(1, 2)):
    print(f"페이지 {page} 크롤링 중...")

    html = fetch_page(BASE_URL=URL, headers=headers, page=page)
    rows = parse_page(html)

    if not rows:
        print("데이터 없음 → 종료")
        break

    all_rows.extend(rows)
    time.sleep(1)

df = pd.DataFrame(all_rows)
print("총 수집 개수:", len(df))



df.to_csv('/home/1team/swdj/1_Work/web_crawling/vender_DB_Chemsrc_url.csv', index=False, encoding='utf-8-sig')






def parse_detail_page(BASE_URL, headers):

    resp = requests.get(BASE_URL, headers=headers, timeout=10, verify = False)
    resp.raise_for_status()
    html = resp.text

    soup = BeautifulSoup(html, "html.parser")

    # 1. 결과를 담을 딕셔너리를 지정된 키와 None 값으로 미리 고정하여 초기화
    detail_data = {"Molecular Formula": None, "PSA": None, "LogP": None}

    # 2. 상세 정보 테이블 찾기
    table = soup.find("table", id="xingTbl")
    if not table:
        return detail_data  # 테이블이 없어도 고정된 딕셔너리(None 상태)를 반환

    # 3. table 내부의 모든 tr class="detail" 항목 가져오기
    rows = table.find_all("tr", class_="detail")

    for row in rows:
        th = row.find("th")
        td = row.find("td")

        if th:
            key = th.get_text(strip=True)

            # 내가 타겟으로 삼은 3가지 고정 키값에 해당하는 경우에만 처리
            if key in detail_data:
                # td 태그가 존재하고 내부 텍스트가 비어있지 않다면 값 추출
                if td and td.get_text(strip=True):
                    # get_text(strip=True)는 그림 속 <sub> 태그 글자(8, 12 등)까지 전부 하나로 이어붙여 줍니다.
                    detail_data[key] = td.get_text(strip=True)
                else:
                    # 값이 비어있다면 None 유지
                    detail_data[key] = None

    return detail_data



url_df = pd.read_csv('/home/1team/swdj/1_Work/web_crawling/vender_DB_Chemsrc_url.csv')
url_df



URLS = url_df['more detail_url']

# 접속 위장 : 크롤러가 아닌 정상적 크롬 브라우저 처럼 보이도록 바꿔주는것
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36"
}


all_rows = []

for url in tqdm(URLS):

    rows = parse_detail_page(BASE_URL=url, headers=headers)

    if not rows:
        break

    all_rows.append(rows)
    time.sleep(1)

df_detail = pd.DataFrame(all_rows)
print("총 수집 개수:", len(df_detail))



import subprocess

def iupac_to_smiles_local_opsin(iupac_name):
    jar_path = '/home/ufslab223/Shared/KSW/GPT/opsin-cli-2.8.0-jar-with-dependencies.jar'  # 본인 경로
    command = ['java', '-jar', jar_path]
    
    result = subprocess.run(command, input = iupac_name, capture_output=True, text=True)

    if result.returncode == 0:
        smiles = result.stdout.strip()
        if smiles:
            return smiles
        else:
            return None
    else:
        raise RuntimeError(f"OPSIN failed: {result.stderr}")

from rdkit import Chem
a= iupac_to_smiles_local_opsin('Disodium 4-nitrophenylphosphate')
Chem.MolFromSmiles(a)
