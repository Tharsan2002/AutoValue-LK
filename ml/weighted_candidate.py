"""Verify and compare the supplied weighted XGBoost package offline."""
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ml.challenger_model import conformal_adjustment
from ml.import_catboost import digest
from ml.tolerance import Estimator, KEY, folds, score

OUT=Path("artifacts/weighted_xgboost")
PARENTS={"age":"YOM","mileage_per_year":"Millage(KM)","engine_rounded":"Engine (cc)",
         "model_normalized":"Model","model_first":"Model"}

def load_vendor(root):
    spec=importlib.util.spec_from_file_location("weighted_package_inference",root/"inference.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def prepare(frame,categories):
    result=frame.copy()
    for col,levels in categories.items():
        result[col]=pd.Categorical(result[col],categories=levels)
    return result

def fit_members(raw,x,y,ids,vocab,params,config):
    base=Estimator("baseline",params).fit(raw.iloc[ids],y[ids],None)
    cats={col:sorted(x.iloc[vocab][col].unique().tolist()) for col in x.select_dtypes("object")}
    weighted=xgb.XGBRegressor(n_estimators=500,max_depth=config["depth"],learning_rate=.06,
          subsample=.9,colsample_bytree=.9,enable_categorical=True,tree_method="hist",
          n_jobs=2,random_state=42,reg_lambda=3)
    weighted.fit(prepare(x.iloc[ids],cats),y[ids],
                 sample_weight=(np.median(y[ids])/np.maximum(y[ids],1))**config["alpha"])
    return base,weighted,cats

def predictions(members,raw,x,ids):
    base,weighted,cats=members
    return base.predict(raw.iloc[ids]),weighted.predict(prepare(x.iloc[ids],cats))

def blend(a,b,w):
    return (1-w)*a+w*b

def choose(y,a,b):
    baseline=score(y,a)["r2"]
    choices=[]
    for w in np.linspace(0,1,101):
        m=score(y,blend(a,b,w))
        if m["r2"]>=baseline-.02:
            choices.append((m["within_10_percent"]+.65*m["within_15_percent"]-.55*m["mape_percent"],float(w)))
    return max(choices)[1]

def shap(members,raw,x,rows,w):
    baseline,weighted,cats=members
    enc, estimator=[step[1] for step in baseline.model.steps]
    columns=x.columns
    p=enc.transform(x.iloc[rows])
    base=estimator.get_booster().predict(xgb.DMatrix(p,nthread=2),pred_contribs=True)
    weighted=weighted.get_booster().predict(xgb.DMatrix(prepare(x.iloc[rows],cats),enable_categorical=True,nthread=2),pred_contribs=True)
    cat_columns=list(x.select_dtypes("object"))
    widths=enc.transformers_[0][1]._n_features_outs
    counts=dict(zip(cat_columns,widths))
    grouped=pd.DataFrame(weighted[:,:-1]*w,columns=columns)
    offset=0
    for col in cat_columns+[c for c in columns if c not in cat_columns]:
        width=counts.get(col,1)
        grouped[col]+=(1-w)*base[:,offset:offset+width].sum(axis=1)
        offset+=width
    assert offset==base.shape[1]-1
    grouped=grouped.T.groupby(lambda col:PARENTS.get(col,col)).sum().T
    bias=blend(base[:,-1],weighted[:,-1],w)
    predicted=blend(*predictions(members,raw,x,rows),w)
    error=np.max(abs(grouped.sum(axis=1)+bias-predicted))
    np.testing.assert_allclose(grouped.sum(axis=1)+bias,predicted,rtol=1e-5,atol=.0005)
    return dict(n=len(rows),max_error=float(error),global_mean_absolute=grouped.abs().mean().to_dict(),
                local=dict(baseline=float(bias[0]),prediction=float(predicted[0]),effects=grouped.iloc[0].to_dict()))

def run():
    package=Path("weighted_xgboost_candidate")
    if not package.is_dir():
        package=Path.cwd()
    supplied=load_vendor(package)
    meta=supplied.meta
    production=Path("artifacts/point.joblib")
    production_hash=digest(production)
    historic=json.loads(Path("artifacts/experiment.json").read_text())
    source=Path("car_price_dataset.csv")
    assert digest(source)==historic["dataset"]["sha256"]
    assert historic["dataset"]["price_multiplier"] is None
    raw=pd.read_csv(source)
    x=supplied.features(raw)[meta["columns"]]
    y=raw.Price.to_numpy()
    with np.load(package/"split_indices.npz",allow_pickle=False) as data:
        tr,va,te,ft=[data[k] for k in ("train","validation","test","final_train")]
    assert np.array_equal(np.union1d(tr,va),ft) and not np.intersect1d(tr,va).size
    assert not np.intersect1d(ft,te).size
    assert np.array_equal(np.union1d(ft,te),np.arange(len(raw)))
    group=x.groupby(KEY).ngroup()
    assert not np.intersect1d(group.iloc[ft],group.iloc[te]).size
    assert not np.intersect1d(group.iloc[tr],group.iloc[va]).size
    supplied_pred=supplied.predict(raw.iloc[te])
    assert np.all(np.isfinite(supplied_pred)&(supplied_pred>0))
    reload=xgb.XGBRegressor()
    reload.load_model(package/"model.ubj")
    np.testing.assert_array_equal(reload.predict(supplied.prepare(raw.iloc[te])),supplied_pred)
    supplied_metrics=score(y[te],supplied_pred)
    for measured,key in dict(r2="r2",mae="mae",rmse="rmse",median_absolute_error="median",mape_percent="mape",
                             within_5_percent="within5",within_10_percent="within10",within_15_percent="within15").items():
        np.testing.assert_allclose(supplied_metrics[measured],meta["test"][key],rtol=1e-6)
    params=historic["models"]["xgboost"]["fit_params"]
    config=meta["selected"]
    val_models=fit_members(raw,x,y,tr,tr,params,config)
    weight=choose(y[va],*predictions(val_models,raw,x,va))
    test_models=fit_members(raw,x,y,ft,tr,params,config)
    p,refit_pred=predictions(test_models,raw,x,te)
    test_models=(test_models[0],reload,meta["categories"])
    q=supplied_pred
    refit_audit=dict(max_prediction_difference=float(np.max(abs(refit_pred-q))),
                     scores=score(y[te],refit_pred))
    retrospective={k:score(y[te],v) for k,v in dict(previous=p,weighted=q,blend=blend(p,q,weight)).items()}
    explanation=shap(test_models,raw,x,te[np.random.default_rng(42).choice(len(te),100,replace=False)],weight)
    timeline=pd.DataFrame(dict(date=pd.to_datetime(raw.Date),group=group))
    dev=timeline.loc[ft].loc[lambda f:f.date.lt(historic["cutoff"])]
    record=[]
    interval=[]
    for index,(prior,validation) in enumerate(folds(dev,4),1):
        dates=np.sort(dev.loc[prior,"date"].unique())
        start,stop=dates[int(.65*len(dates))],dates[int(.83*len(dates))]
        fit=prior[timeline.loc[prior,"date"].lt(start)]
        tuning=prior[timeline.loc[prior,"date"].ge(start)&timeline.loc[prior,"date"].lt(stop)&~group.loc[prior].isin(group.loc[fit])]
        calibration=prior[timeline.loc[prior,"date"].ge(stop)&~group.loc[prior].isin(group.loc[np.r_[fit,tuning]])]
        members=fit_members(raw,x,y,fit,fit,params,config)
        w=choose(y[tuning],*predictions(members,raw,x,tuning))
        a,b=predictions(members,raw,x,validation)
        c=blend(a,b,w)
        center=blend(*predictions(members,raw,x,calibration),w)
        # Conformalize scaled residuals; calibration labels never set blend weights.
        scale=np.maximum(1,center)
        radius=conformal_adjustment(y[calibration]/scale,center/scale,center/scale)
        width=radius*np.maximum(1,c)
        lower=np.maximum(0,c-width)
        upper=c+width
        record.append(pd.DataFrame(dict(actual=y[validation],previous=a,weighted=b,blend=c)))
        interval.append(dict(fold=index,n=len(validation),fit=len(fit),tuning=len(tuning),calibration=len(calibration),
                             weight=w,radius=radius,covered=int(((y[validation]>=lower)&(y[validation]<=upper)).sum()),
                             width=float(np.mean(upper-lower))))
        print("Forward fold",index, "weighted share",w,flush=True)
    records=pd.concat(record)
    later={k:score(records.actual.to_numpy(),records[k].to_numpy()) for k in ("previous","weighted","blend")}
    n=len(records)
    interval_summary=dict(rows=n,coverage=sum(f["covered"] for f in interval)/n,
                          width=sum(f["width"]*f["n"] for f in interval)/n)
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(members=test_models,weight=weight),OUT/"retrospective_blend.joblib",compress=3)
    model_reload=joblib.load(OUT/"retrospective_blend.joblib")
    np.testing.assert_array_equal(blend(*predictions(model_reload["members"],raw,x,te),model_reload["weight"]),
                                  blend(p,q,weight))
    joblib.dump(dict(members=members,weight=w,radius=radius),OUT/"forward_blend.joblib",compress=3)
    assert digest(production)==production_hash
    report=dict(package=str(package),model_hash=digest(package/"model.ubj"),production_hash=production_hash,
        counts=dict(train=len(tr),validation=len(va),test=len(te),refit=len(ft),development=len(dev)),
        retrospective=retrospective,retrospective_weight=weight,weighted_recipe_refit=refit_audit,forward=later,forward_intervals=interval_summary,
        fold_intervals=interval,shap=explanation,columns=list(x),fresh_test=None,production="original XGBoost")
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    run()

