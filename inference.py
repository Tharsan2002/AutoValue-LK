from pathlib import Path
import json,pandas as pd,numpy as np,xgboost as xgb
from features import features
p=Path(__file__).parent; meta=json.loads((p/'metrics.json').read_text()); model=xgb.XGBRegressor(); model.load_model(p/'model.ubj')
def prepare(frame):
 x=features(frame)[meta['columns']].copy()
 for c,levels in meta['categories'].items(): x[c]=pd.Categorical(x[c],categories=levels)
 return x
def predict(frame): return model.predict(prepare(frame))
def explain(frame): return model.get_booster().predict(xgb.DMatrix(prepare(frame),enable_categorical=True),pred_contribs=True)
