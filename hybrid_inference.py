from pathlib import Path
import json,numpy as np,pandas as pd
from inference import predict as base_predict, explain as base_explain
from hybrid import comparable,blend
p=Path(__file__).parent
meta=json.loads((p/'hybrid_metrics.json').read_text())
def predict(frame,original_dataset):
 d=pd.read_csv(original_dataset); idx=np.load(p/'split_indices.npz')['final_train']; n,s=comparable(frame,d.iloc[idx]); b=base_predict(frame); w=meta['selected']['weight']; return blend(b,n,s,w)
def explain_components(frame,original_dataset):
 d=pd.read_csv(original_dataset); idx=np.load(p/'split_indices.npz')['final_train']; n,s=comparable(frame,d.iloc[idx]); b=base_predict(frame); w=meta['selected']['weight']*np.minimum(s/3,1); w=np.where(np.isfinite(n),w,0); adjustment=np.where(np.isfinite(n),w*(n-b),0); return {'base_shap':base_explain(frame),'comparable_adjustment':adjustment,'prediction':b+adjustment,'support':s}
