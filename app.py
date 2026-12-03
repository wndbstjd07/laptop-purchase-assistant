import json
import math
import re
import joblib
import pandas as pd
from common import ROOT, FEATURES

PURPOSES = {
 '1': ('문서 작업 및 인터넷', 8, 256, 0, False),
 '2': ('대학 과제 및 일반 작업', 16, 512, 0, False),
 '3': ('그래픽 디자인 (2D)', 16, 512, 0, False),
 '4': ('영상 편집 (일반 4K)', 32, 1024, 6, True),
 '5': ('고사양 게임', 16, 512, 6, True),
}
RATE = 16.0 # 예시 환산 기준, 실시간 환율 아님

def money(inr): return f'{inr*RATE/10000:,.1f}만원'
def number(prompt, default=None):
    while True:
        s = input(prompt).strip().replace(',','')
        if not s and default is not None: return default
        try:
            x=float(s)
            if math.isfinite(x) and x>0: return x
        except ValueError: pass
        print('0보다 큰 숫자를 입력하세요.')

def purpose():
    print('\n주 사용 목적을 선택하세요.')
    for k,v in PURPOSES.items(): print(k+'. '+v[0])
    print('0. 돌아가기')
    while True:
        k=input('선택: ').strip()
        if k=='0': return None
        if k in PURPOSES: return PURPOSES[k]
        print('목록의 번호를 입력하세요.')

def candidates(df,p):
    name,ram,ssd,vram,dedicated=p
    out=df[(df.ram_gb>=ram)&(df.storage_gb>=ssd)]
    if name.startswith(('문서','대학')):
        out=out[(out.device_category.str.lower()!='gaming') & (out.gpu_type.str.lower()!='dedicated') & (out.ram_gb<=32)]
    if dedicated:
        # Apple 통합 GPU는 VRAM 기준으로 비교할 수 없어 이 단순 필터에서 제외.
        out=out[(out.gpu_type.str.lower()=='dedicated')&(out.gpu_vram_gb>=vram)]
    if name.startswith('그래픽'):
        out=out[(out.display_width_px>=1920)&(out.display_height_px>=1080)]
    return out.copy()

def show(row):
    print(f"  {row['model']} | {row['cpu_series']} {row['cpu_model']} | RAM {row.ram_gb:g}GB / 저장공간 {row.storage_gb:g}GB | {row.gpu_model} | {row.os_name}")
    print(f"  당시 판매가 {money(row.price)} / AI 기준가 {money(row.predicted)}")

def estimate(df):
    p=purpose()
    if p is None: return
    name,ram,ssd,vram,dedicated=p
    pool=candidates(df,p)
    print(f'\n{name} — 탐색 기준: RAM {ram}GB 이상, 저장공간 {ssd}GB 이상'+(f', 외장 GPU VRAM {vram}GB 이상' if dedicated else ''))
    if name.startswith(('문서','대학')): print('일반·휴대용 제품 위주 (게임용 및 외장 GPU 제외)')
    if name.startswith('그래픽'): print('화면 해상도: 1920×1080 이상 (색 정확도는 별도 확인)')
    if pool.empty: print('조건에 맞는 데이터가 없습니다.'); return
    q=pool.predicted.quantile([.25,.5,.75])
    print('\n====== 예산 안내 ======')
    print(f'선택한 사용 목적: {name}')
    print(f'권장 사양: RAM {ram}GB 이상 / SSD {ssd}GB 이상')
    print(f'최소 예산: {money(q.iloc[0])}')
    print('  조건에 맞는 제품 중 비교적 저렴한 가격대를 참고한 금액입니다.')
    print(f'권장 예산: {money(q.iloc[2])}')
    print('  제품을 고를 때 선택의 폭을 넓힐 수 있도록 여유를 둔 금액입니다.')
    print(f'참고: 조건을 충족하는 과거 제품 {len(pool)}개의 AI 예상 가격 가운데 낮은 쪽 25% 지점부터 높은 쪽 25% 지점까지를 기준으로 계산했습니다.')
    print(f'  최소 예산은 실제 최저가가 아니며, 가운데 값은 {money(q.iloc[1])}입니다.')
    print('  과거 인도 판매 목록을 바탕으로 한 참고치로, 현재 국내 가격이나 실제 작업 성능을 보장하지 않습니다.')
    print('사양 기준은 개발자가 정한 탐색 기준입니다.')

def assess(df,mae):
    print('\n구매하려는 노트북의 모델명 또는 비슷한 모델명을 검색하세요.')
    key=input('모델명 / 제품명 (예: MacBook Air, IdeaPad): ').strip()
    if not key: print('검색어를 입력해야 합니다.'); return
    pool=df[df.model.str.contains(key,case=False,regex=False)].sort_values('price').head(20).reset_index(drop=True)
    if pool.empty: print('데이터에 없는 모델입니다. 비슷한 이름으로 다시 검색하세요.'); return
    for i,row in pool.iterrows():
        print(f'{i+1}. {row.model} | {row.cpu_series} | {row.ram_gb:g}GB / {row.storage_gb:g}GB | {row.gpu_model}')
    while True:
        s=input('사양이 가장 일치하는 번호 (0=돌아가기): ').strip()
        if s=='0': return
        if s.isdigit() and 1<=int(s)<=len(pool): break
        print('목록 번호를 입력하세요.')
    row=pool.iloc[int(s)-1]
    print('\n선택한 비교 기준 모델:'); show(row)
    paid=number('실제 판매가를 만원 단위로 입력 (예: 120): ')*10000/RATE
    ref=row.predicted; diff=(paid/ref-1)*100
    print('\n====== 가격 비교 결과 ======')
    print(f'AI 예상 가격: {money(ref)}')
    print(f'실제 판매가: {money(paid)}')
    if paid > ref:
        print(f'가격 차이: AI 예상가보다 {money(paid-ref)} 비쌈 (+{diff:.1f}%)')
    elif paid < ref:
        print(f'가격 차이: AI 예상가보다 {money(ref-paid)} 저렴 ({diff:.1f}%)')
    else:
        print('가격 차이: 없음 (0.0만원, 0.0%)')
    tolerance=max(.1*ref,mae)
    if abs(paid-ref)<=tolerance:
        label='적정 가격대'
        reason='AI 예상가와 허용 오차 범위 안입니다.'
    elif paid>ref:
        label='비싼 편'
        reason='AI 예상가보다 높고 허용 오차를 초과했습니다.'
    else:
        label='저렴한 편'
        reason='AI 예상가보다 낮고 허용 오차를 초과했습니다.'
    print(f'판정: {label} — {reason}')
    print(f'참고 허용 오차: ±{money(tolerance)}')
    print('※ 과거 인도 가격 기준. 국내 시세와 제품 상태는 미반영.')

def short_model(value):
    # 긴 제조사 품번은 화면에서 생략하고 제품군 이름은 유지.
    parts = str(value).replace('\u200e', '').split()
    for i, token in enumerate(parts):
        if i >= 2 and re.fullmatch(r'[A-Za-z0-9-]{7,}', token) and sum(c.isdigit() for c in token) >= 2 and any(c.isalpha() for c in token):
            parts = parts[:i]
            break
    return ' '.join(parts)

def storage_text(gb):
    return f'{gb/1024:g}TB' if gb >= 1024 and gb % 1024 == 0 else f'{gb:g}GB'

def recommend(df):
    p=purpose()
    if p is None: return
    budget=number('최대 예산 (만원 단위, 예: 120): ')*10000/RATE
    pool=candidates(df,p)
    pool=pool[pool.price<=budget].copy()
    if pool.empty:
        print('예산과 용도에 맞는 제품이 없습니다.')
        print('예산을 높이거나 다른 용도를 선택해 다시 검색해 보세요.')
        return
    pool['ratio']=pool.price/pool.predicted
    pool=pool.sort_values(['ratio','price']).drop_duplicates('model').head(3)
    print(f'\n====== {p[0]}용 노트북 추천 ======')
    print(f'최대 예산: {money(budget)}')
    print('AI 예상 가격에 비해 저렴한 순서로 추천합니다.')
    for i,(_,row) in enumerate(pool.iterrows(),1):
        print('\n'+'-'*42)
        print(f'{i}순위. {short_model(row.model)}')
        print(f'  가격: {money(row.price)}')
        print(f'  사양: {row.cpu_series} / RAM {row.ram_gb:g}GB / 저장공간 {storage_text(row.storage_gb)} / {row.gpu_model}')
        diff=row.predicted-row.price
        if abs(diff)*RATE/10000 < .05:
            print('  AI 예상 가격과 비슷함')
        elif diff>0:
            print(f'  AI 예상 가격보다 {money(diff)} 저렴')
        else:
            print(f'  AI 예상 가격보다 {money(-diff)} 비쌈')
        print(f'  남는 예산: {money(budget-row.price)}')
    print('\n※ 2025년 12월 인도 판매가 기준. 현재 국내 시세 및 성능 순위는 아님.')

def main():
    global RATE
    if not all((ROOT/f).exists() for f in ['model.joblib','catalog.csv','metrics.json']):
        print('먼저 python3 train.py 를 실행하세요.'); return
    model=joblib.load(ROOT/'model.joblib')
    df=pd.read_csv(ROOT/'catalog.csv')
    for c in FEATURES:
        if c in ['brand','device_category','cpu_brand','cpu_series','cpu_model','gpu_brand','gpu_model','gpu_type','os_name']:
            df[c]=df[c].fillna('Unknown').astype(str)
    df['predicted']=model.predict(df[FEATURES]).clip(1, None)
    mae=json.loads((ROOT/'metrics.json').read_text())['test_mae_inr']
    print('2025년 12월 인도 판매 목록 기반 교육용 서비스입니다. 한국 현재 시세가 아닙니다.')
    RATE=number('원화 환산 기준 (1 INR당 원, 기본 예시 16 / 엔터): ',16)
    while True:
        print('\n====== 노트북 구매 도우미 ======')
        print('1. 용도별 구매 예산 산정\n2. 판매가 적정성 판단\n3. 예산에 맞는 제품 추천\n0. 종료')
        choice=input('기능 선택: ').strip()
        if choice=='0': break
        if choice=='1': estimate(df)
        elif choice=='2': assess(df,mae)
        elif choice=='3': recommend(df)
        else: print('0~3 중에서 선택하세요.')
if __name__=='__main__':
    try: main()
    except (KeyboardInterrupt, EOFError): print('\n종료합니다.')
