import numpy as np,pandas as pd,json,sys
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from features import features
p=Path(__file__).parent; d=pd.read_csv(sys.argv[1]); x=features(d); y=d.Price.to_numpy(); z=np.load(p/'split_indices.npz'); tr,va,te,ft=[z[k] for k in ['train','validation','test','final_train']]; cats={c:sorted(x.iloc[tr][c].unique().tolist()) for c in x.select_dtypes('object')}
for c in cats: x[c]=pd.Categorical(x[c],categories=cats[c])
def metrics(a,b):
 e=abs(a-b); r=e/abs(a); return dict(r2=r2_score(a,b),mae=e.mean(),rmse=np.sqrt((e**2).mean()),median=np.median(e),mape=r.mean()*100,**{f'within{k}':100*(r<=k/100).mean() for k in [5,10,15]})
def fit(idx,depth,alpha):
 m=XGBRegressor(n_estimators=500,max_depth=depth,learning_rate=.06,subsample=.9,colsample_bytree=.9,enable_categorical=True,tree_method='hist',n_jobs=4,random_state=42,reg_lambda=3); m.fit(x.iloc[idx],y[idx],sample_weight=(np.median(y[idx])/np.maximum(y[idx],1))**alpha); return m
results=[]
for depth,alpha in [(5,0),(7,0),(5,.7),(7,.7),(7,1.3)]:
 m=fit(tr,depth,alpha); pred=m.predict(x.iloc[va]); r=metrics(y[va],pred); r.update(depth=depth,alpha=alpha); results.append(r); print(r,flush=True)
best=max(results,key=lambda r:r['within5']+r['within10']+r['within15']); m=fit(ft,best['depth'],best['alpha']); m.save_model(p/'model.ubj'); pred=m.predict(x.iloc[te]); test=metrics(y[te],pred); print('TEST',test,flush=True); (p/'metrics.json').write_text(json.dumps(dict(validation=results,selected=best,test=test,categories=cats,columns=list(x.columns),warning='Previously inspected test split; retrospective only.'),indent=2))
