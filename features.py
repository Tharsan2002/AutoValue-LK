import pandas as pd
import numpy as np
def features(d):
    x=d.drop(columns=['Price','Unnamed: 0','Date'],errors='ignore').copy()
    for c in x.select_dtypes('object'): x[c]=x[c].fillna('unknown').str.strip().str.lower()
    x['model_normalized']=x.Model.str.replace(r'[^a-z0-9]+',' ',regex=True).str.strip()
    x['model_first']=x.model_normalized.str.split().str[0].fillna('unknown')
    x['age']=2025-x.YOM
    x['mileage_per_year']=x['Millage(KM)']/x.age.clip(lower=1)
    x['engine_rounded']=(x['Engine (cc)']/100).round()*100
    return x
