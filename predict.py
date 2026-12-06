import json
from pathlib import Path
import pandas as pd
from catboost import CatBoostRegressor, Pool
from features import features
ROOT=Path(__file__).resolve().parent
META=json.loads((ROOT/'metrics.json').read_text())
MODEL=CatBoostRegressor()
MODEL.load_model(str(ROOT/'model.cbm'))
def predict(record):
    x=features(pd.DataFrame([record]))[META['columns']]
    price=float(MODEL.predict(x)[0])
    s=MODEL.get_feature_importance(Pool(x,cat_features=META['categorical']),type='ShapValues')[0]
    return {'price_dataset_units':price,'baseline':float(s[-1]),'contributions':dict(zip(META['columns'],map(float,s[:-1])))}
