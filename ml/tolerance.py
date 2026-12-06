import json
from pathlib import Path
import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from features import features
from ml.challenger import metrics
from ml.challenger_model import conformal_adjustment

OUT=Path("artifacts/tolerance")
KEY=["Brand","model_normalized","YOM","Engine (cc)","Millage(KM)","Gear","Fuel Type"]
LEVELS=[["Brand"],["brand_model"],["brand_model","age_band"],["brand_model","age_band","engine_band"]]

def transform(d,extra):
    x=features(d)
    if extra:
        x["brand_model"]=x.Brand+"|"+x.model_normalized
        x["variant"]=x.model_normalized.str.split(n=1).str[1].fillna("unknown")
        x["age_band"]=x.age//3
        x["engine_band"]=x["Engine (cc)"]//250
        x["age_mileage"]=x.age*np.log1p(x["Millage(KM)"])
    return x

def comparable(x,y,q):
    prior=np.full(len(q),np.median(y))
    for keys in LEVELS:
        stats=x.assign(target=y).groupby(keys).target.agg(["median","size"])
        matched=q[keys].merge(stats,left_on=keys,right_index=True,how="left")
        n=matched["size"].fillna(0).to_numpy()
        prior=(5*prior+n*matched["median"].fillna(0).to_numpy())/(5+n)
    return prior

def score(y,p):
    return {**metrics(y,p),"within_20_percent":float(100*np.mean(np.abs(y-p)<=.2*y))}

def utility(y,p):
    m=score(y,p)
    return m["within_10_percent"]+.65*m["within_15_percent"]-.55*m["mape_percent"]-150*max(0,.9-m["r2"])

def relative(y,p):
    r=(p-y)/y
    den=np.sqrt(1+(r/.1)**2)
    return r/(y*den),1/(y*y*den**3)

class Estimator:
    def __init__(self,name,params,extra=False):
        self.name,self.params,self.extra=name,params,extra

    def fit(self,d,y,g):
        x=transform(d,self.extra)
        if self.extra:
            self.reference,self.labels=x.copy(),y.copy()
        if self.name=="comparable":
            return self
        if self.extra:
            dates=pd.to_datetime(d.Date).to_numpy()
            groups=np.asarray(g)
            encoded=np.full(len(x),50.)
            for date in np.unique(dates):
                b=np.flatnonzero(dates==date)
                a=np.flatnonzero((dates<date)&~np.isin(groups,groups[b]))
                if len(a):
                    encoded[b]=comparable(x.iloc[a],y[a],x.iloc[b])
            x["comparable"]=encoded
        cats=list(x.select_dtypes(include=["object","string"]).columns)
        if self.name=="cat_log":
            self.model=CatBoostRegressor(**self.params,cat_features=cats,thread_count=2,verbose=False,random_seed=42,allow_writing_files=False)
        else:
            enc=make_column_transformer((OneHotEncoder(handle_unknown="ignore",min_frequency=3),cats),remainder="passthrough")
            estimator=LGBMRegressor(**self.params,n_jobs=2,verbosity=-1,random_state=42) if self.name=="lgb_log" else XGBRegressor(**self.params,n_jobs=2,tree_method="hist",random_state=42)
            self.model=make_pipeline(enc,estimator)
        options={"xgbregressor__sample_weight":np.median(y)/y} if self.name=="xgb_weighted" else {}
        self.model.fit(x,np.log(y) if self.name.endswith("_log") else y,**options)
        return self

    def predict(self,d):
        x=transform(d,self.extra)
        if self.name=="comparable":
            return comparable(self.reference,self.labels,x)
        if self.extra:
            x["comparable"]=comparable(self.reference,self.labels,x)
        if self.name=="lgb_log":
            enc,model=self.model.steps
            p=model[1].booster_.predict(enc[1].transform(x),num_threads=2)
        else:
            p=self.model.predict(x)
        return np.exp(p) if self.name.endswith("_log") else p

def candidate(name,trial,base):
    if name=="baseline":
        return Estimator(name,base)
    if name=="comparable":
        return Estimator(name,{},True)
    extra=trial.suggest_categorical("extra",[False,True])
    n=trial.suggest_int("rounds",120,240,step=40)
    depth=trial.suggest_int("depth",4,8)
    rate=trial.suggest_float("rate",.06,.17,log=True)
    if name=="cat_log":
        params=dict(iterations=n,depth=min(depth,6),learning_rate=rate)
    else:
        params=dict(n_estimators=n,max_depth=depth,learning_rate=rate,reg_lambda=2)
        if name.startswith("xgb"):
            params.update(objective={"xgb_weighted":"reg:absoluteerror","xgb_robust":"reg:pseudohubererror","xgb_relative":relative}.get(name,"reg:squarederror"))
            if name=="xgb_relative":
                params.update(base_score=50,min_child_weight=.0001,reg_lambda=.01)
    return Estimator(name,params,extra)

def folds(meta,n):
    dates=np.sort(meta.date.unique())
    for left,right in TimeSeriesSplit(n_splits=n).split(dates):
        a=meta.index[meta.date.isin(dates[left])]
        b=meta.index[meta.date.isin(dates[right]) & ~meta.group.isin(meta.loc[a,"group"])]
        yield a,b

def quantiles(raw,y,a,c,b):
    x=transform(raw,False)
    cats=list(x.select_dtypes(include=["object","string"]).columns)
    models=[CatBoostRegressor(iterations=120,depth=5,learning_rate=.1,cat_features=cats,
              thread_count=2,random_seed=42,verbose=False,allow_writing_files=False,
              loss_function=f"Quantile:alpha={q}").fit(x.loc[a],y[a]) for q in (.1,.9)]
    def bounds(ids):
        return np.sort([m.predict(x.loc[ids]) for m in models],axis=0)
    adj=conformal_adjustment(y[c],*bounds(c))
    low,high=bounds(b)
    def interval(delta):
        delta=np.maximum(delta,-(high-low)/2)
        lo=np.maximum(0,low-delta)
        hi=np.maximum(lo,high+delta)
        return dict(covered=int(((y[b]>=lo)&(y[b]<=hi)).sum()),width=float((hi-lo).mean()))
    return models,adj,interval(0),interval(adj)

class Blend:
    def __init__(self,models,weights):
        self.models,self.weights=models,weights
    def predict(self,x):
        p=np.column_stack([m.predict(x) for m in self.models])
        return self.weights.predict(p) if isinstance(self.weights,Ridge) else p@self.weights

def run():
    raw=pd.read_csv("car_price_dataset.csv")
    y=raw.Price.to_numpy()
    legacy=json.loads(Path("artifacts/experiment.json").read_text())
    supplied=json.loads(Path("artifacts/supplied_catboost/evaluation.json").read_text())
    with np.load("split_indices.npz",allow_pickle=False) as pack:
        allowed=pack["final_train"]
    meta=pd.DataFrame(dict(date=pd.to_datetime(raw.Date),group=transform(raw,False).groupby(KEY).ngroup()))
    dev=meta.loc[allowed].loc[lambda m:m.date.lt(legacy["cutoff"])]
    base=legacy["models"]["xgboost"]["fit_params"]
    names=["baseline","xgb_log","xgb_weighted","xgb_relative","xgb_robust","cat_log","lgb_log","comparable"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows,history=[],[]
    for fold,(prior,b) in enumerate(folds(dev,4),1):
        dates=np.sort(dev.loc[prior,"date"].unique())
        cut=dates[int(.8*len(dates))]
        a=prior[meta.loc[prior,"date"].lt(cut)]
        c=prior[meta.loc[prior,"date"].ge(cut)&~meta.loc[prior,"group"].isin(meta.loc[a,"group"])]
        inner=list(folds(dev.loc[a],2))
        truth=np.concatenate([y[v] for _,v in inner])
        estimates,fitted,oof,trials={},{},{},{}
        def fit(name,t,ids):
            return candidate(name,t,base).fit(raw.loc[ids],y[ids],meta.loc[ids,"group"])
        for name in names:
            def evaluate(t):
                pred=np.concatenate([fit(name,t,z).predict(raw.loc[v]) for z,v in inner])
                t.set_user_attr("pred",pred.tolist())
                return utility(truth,pred)
            study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
            if name not in ("baseline","comparable"):
                study.enqueue_trial({"extra":False})
                study.enqueue_trial({"extra":True})
            study.optimize(evaluate,n_trials=1 if name in ("baseline","comparable") else 3)
            best=study.best_trial
            oof[name]=best.user_attrs["pred"]
            fitted[name]=fit(name,optuna.trial.FixedTrial(best.params),a)
            trials[name]=[dict(params=t.params,score=t.value) for t in study.trials]
        matrix=np.column_stack(list(oof.values()))
        weights=max(np.random.default_rng(42).dirichlet(np.full(len(names),.3),150),key=lambda w:utility(truth,matrix@w))
        stack=Ridge(positive=True,alpha=80).fit(matrix,truth)
        members=list(fitted.values())
        fitted["weighted_ensemble"]=Blend(members,weights)
        fitted["stacked_ensemble"]=Blend(members,stack)
        estimates={name:model.predict(raw.loc[b]) for name,model in fitted.items()}
        q,delta,uncal,cal=quantiles(raw,y,a,c,b)
        history.append(dict(fold=fold,fit=len(a),calibration=len(c),validation=len(b),trials=trials,
                            raw_interval=uncal,conformal_interval=cal,delta=delta,
                            scores={k:score(y[b],p) for k,p in estimates.items()}))
        rows.append(pd.DataFrame(dict(actual=y[b],**estimates),index=b))
        print("Fold",fold,{k:round(score(y[b],p)["within_10_percent"],2) for k,p in estimates.items()},flush=True)
    frame=pd.concat(rows)
    actual=frame.pop("actual").to_numpy()
    results={k:score(actual,frame[k].to_numpy()) for k in frame}
    eligible=[k for k,m in results.items() if m["r2"]>=.90]
    selected=max(eligible or list(results),key=lambda k:utility(actual,frame[k].to_numpy()))
    x=transform(raw.loc[frame.index],True)
    x["year_band"]=x.YOM//5*5
    x["mileage_band"]=x["Millage(KM)"]//55000*55000
    x["price_segment"]=pd.qcut(actual,4).astype(str)
    x["error"]=abs(frame[selected]-actual)/actual
    breakdown={}
    for field in ("Brand","model_normalized","variant","year_band","mileage_band","Condition","engine_band","price_segment"):
        breakdown[field]=x.groupby(field).error.agg(n="size",mape="mean",over10=lambda s:(s>.1).mean(),
             over15=lambda s:(s>.15).mean()).sort_values("n",ascending=False).head(30).reset_index().to_dict("records")
    OUT.mkdir(parents=True,exist_ok=True)
    model=fitted[selected]
    # Native models and the existing serving artifact remain separate.
    joblib.dump(dict(model=model,quantiles=q,delta=delta),OUT/"candidate.joblib",compress=3)
    reloaded=joblib.load(OUT/"candidate.joblib")
    np.testing.assert_allclose(reloaded["model"].predict(raw.loc[b[:10]]),frame.loc[b[:10],selected])
    from ml.tolerance_shap import shapley
    bg=raw.loc[a].drop(columns=["Price","Date","Unnamed: 0"]).sample(2,random_state=42)
    explained=[shapley(model,bg,row) for _,row in bg.iterrows()]
    report=dict(historical=supplied["xgboost_shared_features"],development_rows=len(dev),validation_rows=len(frame),
        selected=selected,r2_constraint_met=bool(eligible),models=results,folds=history,breakdown=breakdown,
        shap=explained,global_shap={k:float(np.mean([abs(e["effects"][k]) for e in explained])) for k in bg},
        audit=dict(raw_missing=int(raw.isna().sum().sum()),duplicates=int(raw.drop(columns="Unnamed: 0").duplicated().sum()),
            raw_models=int(raw.Model.nunique()),normalized_models=int(transform(raw,False).model_normalized.nunique()),
            max_price=float(raw.Price.max())),fresh_test=None)
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(models=results,selected=selected,rows=len(frame)),indent=2))

if __name__=="__main__":
    from ml.tolerance import run as execute
    execute()

