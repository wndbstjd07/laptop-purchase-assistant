# 노트북 구매 도우미
2025년 12월 인도 온라인 판매 목록 기반 회귀 모델. 한국 실시간 가격이 아니다. 원화 환산값은 사용자 지정(기본 1 INR=16원이라는 예시 가정). 실제 환율이나 가격은 별도 확인한다.

## 맥에서 실행
VS Code에서 이 폴더를 열고 새 터미널에서 아래를 순서대로 실행한다.
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 train.py
python3 app.py
```
train.py가 원본 CSV를 자동 다운로드한다. 실패 시 다음 링크를 브라우저로 열어 CSV 원본을 `data.csv`로 저장하고 다시 학습한다.
https://github.com/abhinavflac/laptops-specs-dataset/blob/main/data/processed/laptops_cleaned.csv
원본 직접 링크: https://raw.githubusercontent.com/abhinavflac/laptops-specs-dataset/main/data/processed/laptops_cleaned.csv
출처: abhinavflac, Laptops Cleaned Dataset, Smartprix 인도 시장, 2025-12. https://github.com/abhinavflac/laptops-specs-dataset

## 기능
1. 용도별 예산: 개발자 정의 최소 사양으로 실제 목록을 거르고, 예측 가격 중앙값과 사분위 범위를 표시.
2. 판매가 판단: 제품명 검색 후 같은 사양을 선택, 입력 가격과 모델 예측 기준가 비교. 목록 외 신제품의 가격은 평가하지 않는다. 훈련에 사용한 제품에 대한 예측일 수 있다.
3. 제품 추천: 용도와 예산으로 실제 과거 판매 목록을 필터링하고 당시 판매가/예측가가 낮은 순으로 최대 5개 표시. 현재 구매 가능 여부나 성능 순위가 아니다.

## 모델 평가 및 제출
동일 입력 사양은 같은 그룹으로 묶고 80:20 분리한다. 학습 그룹 내 4-fold 교차검증으로 모델을 선택하고 시험 그룹 R², MAE, RMSE를 출력한다. 이후 전체 데이터로 배포 모델을 학습하고 joblib로 저장한다. `metrics.json`의 실제 수치를 보고서에 반영한다. 0.8 미달이면 추가 튜닝 필요. Python/패키지 버전으로 수치가 달라질 수 있다. 본 파일의 코드 초안은 ChatGPT로 생성했으며 실제 Copilot 활용과 기능별 commit/push는 학생이 직접 진행한다. 실행 확인 후 `python3 -m pip freeze > requirements.txt`로 사용 환경을 기록할 수 있다.
