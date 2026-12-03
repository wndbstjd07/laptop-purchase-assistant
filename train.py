import json
import urllib.request
import shutil
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from common import ROOT, SOURCE, CAT, NUM, FEATURES, clean

def get_data():
    path = ROOT / 'data.csv'
    if not path.exists():
        print('공개 데이터셋 다운로드 중...')
        tmp = ROOT / 'data.tmp'
        try:
            req = urllib.request.Request(SOURCE, headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=60) as r, tmp.open('wb') as f:
                shutil.copyfileobj(r, f)
            pd.read_csv(tmp, nrows=2)[FEATURES + ['model','price']]
            tmp.replace(path)
        except Exception as e:
            if tmp.exists(): tmp.unlink()
            raise SystemExit('다운로드 실패: %s\nREADME.md의 원본 링크에서 CSV를 다운로드하여 data.csv로 저장한 뒤 다시 실행하세요.' % e)
    return pd.read_csv(path)

def pipeline(model):
    prep = ColumnTransformer([
        ('num', Pipeline([('fill', SimpleImputer(strategy='median')),('scale', StandardScaler())]), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT)], sparse_threshold=0)
    return Pipeline([('prep',prep),('model',model)])

def main():
    raw = get_data()
    df = clean(raw)
    if len(df) < 100: raise SystemExit('데이터가 너무 적습니다. 원본 CSV를 확인하세요.')
    X, y = df[FEATURES], df.price
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
    models = {
        'Ridge': Ridge(alpha=10),
        'RandomForest': RandomForestRegressor(n_estimators=200,min_samples_leaf=2,max_features=.8,random_state=42,n_jobs=-1),
        'ExtraTrees': ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=1.0,random_state=42,n_jobs=-1),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=250,max_depth=3,learning_rate=.05,loss='huber',random_state=42),
        'GradientBoosting_tuned': GradientBoostingRegressor(n_estimators=350,max_depth=4,learning_rate=.05,random_state=42),
    }
    scores = {}
    for name, model in models.items():
        p = pipeline(model)
        cv = cross_val_score(p,X.iloc[tr],y.iloc[tr],groups=groups[tr],cv=GroupKFold(4),scoring='r2')
        scores[name] = {'cv_r2':float(cv.mean())}
        print('%s: 교차검증 R² %.4f' % (name,cv.mean()), flush=True)
    best = max(scores,key=lambda k:scores[k]['cv_r2'])
    p = pipeline(models[best]); p.fit(X.iloc[tr],y.iloc[tr]); pred = p.predict(X.iloc[te])
    metrics = {'raw_rows':len(raw),'clean_rows':len(df),'train_rows':len(tr),'test_rows':len(te),'models':scores,'selected':best,'test_r2':float(r2_score(y.iloc[te],pred)),'test_mae_inr':float(mean_absolute_error(y.iloc[te],pred)),'test_rmse_inr':float(mean_squared_error(y.iloc[te],pred)**.5),'price_min_inr':float(y.min()),'price_median_inr':float(y.median()),'price_max_inr':float(y.max())}
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print('목표 R² 0.8:', '충족' if metrics['test_r2']>=.8 else '미충족 — 보고서에 그대로 기록하세요.')
    # 평가 이후 전체 데이터로 배포 모델 재학습. 시험 점수는 위의 분리 모델에서 산출.
    p.fit(X,y)
    joblib.dump(p, ROOT/'model.joblib',compress=3)
    df.to_csv(ROOT/'catalog.csv',index=False)
    (ROOT/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    print('모델 저장 완료. python3 app.py 를 실행하세요.')
if __name__=='__main__': main()
