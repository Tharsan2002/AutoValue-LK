import sys,json,numpy as np,pandas as pd,xgboost as xgb
from pathlib import Path
from sklearn.metrics import r2_score
from inference import prepare,predict
from hybrid import comparable,blend
p=Path(__file__).parent; d=pd.read_csv(sys.argv[1]); z=np.load(p/'split_indices.npz'); tr,va,ft,te=[z[k] for k in ['train','validation','final_train','test']]; x=prepare(d); y=d.Price.to_numpy()
def metrics(a,b):
 e=abs(a-b);r=e/abs(a);return dict(r2=r2_score(a,b),mae=e.mean(),rmse=np.sqrt((e**2).mean()),median=np.median(e),mape=r.mean()*100,**{f'within{k}':100*(r<=k/100).mean() for k in [5,10,15,20]})
m=xgb.XGBRegressor(n_estimators=500,max_depth=5,learning_rate=.06,subsample=.9,colsample_bytree=.9,enable_categorical=True,tree_method='hist',n_jobs=4,random_state=42,reg_lambda=3);m.fit(x.iloc[tr],y[tr],sample_weight=(np.median(y[tr])/np.maximum(y[tr],1))**.7); b=m.predict(x.iloc[va]); n,s=comparable(d.iloc[va],d.iloc[tr]); results=[]
for w in [0,.1,.2,.3,.4,.5,.6,.8,1]:
 r=metrics(y[va],blend(b,n,s,w));r['weight']=w;results.append(r)
best=max(results,key=lambda r:r['within5']+r['within10']+r['within15']);b=predict(d.iloc[te]);n,s=comparable(d.iloc[te],d.iloc[ft]);test=metrics(y[te],blend(b,n,s,best['weight']));base=metrics(y[te],b);print('WEIGHT',best['weight'],'TEST',test,'BASE',base,flush=True);(p/'hybrid_metrics.json').write_text(json.dumps(dict(validation=results,selected=best,test=test,baseline=base,warning='Previously inspected split; retrospective only.'),indent=2));
