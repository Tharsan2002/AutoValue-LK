import numpy as np,pandas as pd
from features import features

def comparable(query,reference,k=5):
 q=features(query); r=features(reference); prices=reference.Price.to_numpy(); out=[]; support=[]
 for _,v in q.iterrows():
  mask=(r.Brand==v.Brand)&(r.model_first==v.model_first); a=r.loc[mask]; p=prices[mask.to_numpy()]
  if not len(a): out.append(np.nan);support.append(0);continue
  dist=abs(a.YOM-v.YOM)/2+abs(np.log1p(a['Millage(KM)'].clip(lower=0))-np.log1p(max(v['Millage(KM)'],0)))*.4+abs(a['Engine (cc)']-v['Engine (cc)'])/400
  for c,w in [('model_normalized',.8),('Gear',1),('Fuel Type',1),('Condition',1)]: dist=dist+w*(a[c]!=v[c])
  ix=np.argsort(dist.to_numpy())[:k]; dd=dist.to_numpy()[ix]; weights=np.exp(-dd); pp=p[ix]; order=np.argsort(pp); med=pp[order][np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)]; out.append(med);support.append(int((dd<=2).sum()))
 return np.array(out),np.array(support)
def blend(base,near,support,weight):
 w=weight*np.minimum(support/3,1); return np.where(np.isfinite(near),base*(1-w)+near*w,base)
