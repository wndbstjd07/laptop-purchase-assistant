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
1. 용도별 예산: 용도별 사양 기준에 맞는 제품을 선별하고, AI 예측 가격을 바탕으로 최소 예산(25백분위), 권장 예산(75백분위), 중앙값 및 권장 사양을 표시한다.
2. 판매가 판단: 제품명 검색 후 해당 제품을 선택하고, 입력한 판매 가격과 모델 예측 가격을 비교한다. 가격 차이를 금액과 비율로 표시하고 적정 가격대, 비싼 편, 저렴한 편으로 판정한다. 목록 외 신제품의 가격은 평가하지 않으며, 훈련에 사용한 제품에 대한 예측일 수 있다.
3. 제품 추천: 용도와 예산에 맞는 제품을 선별하고 당시 판매가/예측가 비율이 낮은 순으로 최대 3개를 추천한다. 핵심 사양, 판매 가격, 예측 가격과의 차이 및 남는 예산을 표시한다. 현재 구매 가능 여부나 성능 순위를 의미하지 않는다.

## 모델 평가
동일 입력 사양은 같은 그룹으로 묶고 약 80:20으로 분리한다. 학습 그룹 내 4-fold 교차검증으로 모델을 선택하고 시험 그룹의 R², MAE, RMSE를 산출한다. 이후 전체 데이터로 모델을 재학습하고 joblib로 저장한다.

- 전체 데이터: 992건
- 학습 데이터: 789건
- 시험 데이터: 203건
- 최종 모델: Gradient Boosting (하이퍼파라미터 튜닝 적용)
- 시험 R²: 0.9298
- MAE: 11,751.57 INR
- RMSE: 19,676.13 INR

세부 평가 결과는 `metrics.json`에서 확인할 수 있다. Python 및 라이브러리 버전에 따라 결과가 달라질 수 있다.
