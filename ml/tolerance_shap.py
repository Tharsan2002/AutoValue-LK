from math import comb
import numpy as np

def shapley(model,background,row):
    n=len(background.columns)
    masks=np.arange(1<<n)
    batches=background.iloc[np.tile(np.arange(len(background)),len(masks))].reset_index(drop=True)
    for i,key in enumerate(background):
        batches.loc[np.repeat((masks&(1<<i))!=0,len(background)),key]=row[key]
    values=model.predict(batches).reshape(len(masks),len(background)).mean(axis=1)
    sizes=np.array([int(mask).bit_count() for mask in masks])
    weights=np.array([1/(n*comb(n-1,k)) for k in range(n)])
    effects={}
    for i,key in enumerate(background):
        subset=masks[(masks&(1<<i))==0]
        effects[key]=float(np.sum(weights[sizes[subset]]*(values[subset|(1<<i)]-values[subset])))
    error=abs(values[0]+sum(effects.values())-values[-1])
    np.testing.assert_allclose(error,0,atol=1e-7)
    return dict(baseline=float(values[0]),prediction=float(values[-1]),effects=effects,error=float(error))

