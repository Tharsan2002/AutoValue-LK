"""Evaluate the comparable hybrid without changing the serving artifact."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import hybrid
import hybrid_inference
import inference
from ml.challenger_model import conformal_adjustment
from ml.tolerance import KEY, folds, score
from ml.weighted_candidate import fit_members, predictions, blend, digest, shap

OUT = Path("artifacts/comparable_hybrid")


def select(y, base, alternative):
    minimum = min(.94, score(y, base)["r2"])
    options = []
    for w in np.linspace(0, 1, 101):
        m = score(y, blend(base, alternative, w))
        if m["r2"] >= minimum:
            options.append((sum(m[f"within_{p}_percent"] for p in (5, 10, 15)), -m["mape_percent"], -w))
    return -max(options)[2]


def compare(members, raw, x, ids, reference, old_weight, neighbor_weight):
    assert not np.intersect1d(ids, reference).size
    p, q = predictions(members, raw, x, ids)
    near, support = hybrid.comparable(raw.iloc[ids], raw.iloc[reference])
    return blend(p, q, old_weight), hybrid.blend(q, near, support, neighbor_weight), near, support


def run():
    source = Path("car_price_dataset.csv")
    production = Path("artifacts/point.joblib")
    original_hash = digest(production)
    legacy = json.loads(Path("artifacts/experiment.json").read_text())
    assert digest(source) == legacy["dataset"]["sha256"]
    assert legacy["dataset"]["price_multiplier"] is None
    raw = pd.read_csv(source)
    x = inference.features(raw)[inference.meta["columns"]]
    y = raw.Price.to_numpy()
    with np.load("split_indices.npz", allow_pickle=False) as z:
        tr, va, ft, te = [z[k] for k in ("train","validation","final_train","test")]
    assert np.array_equal(np.union1d(tr,va),ft)
    assert not np.intersect1d(tr,va).size
    assert not np.intersect1d(ft,te).size
    assert np.array_equal(np.union1d(ft,te),np.arange(len(raw)))
    groups = x.groupby(KEY).ngroup()
    assert not np.intersect1d(groups.iloc[ft],groups.iloc[te]).size
    assert not np.intersect1d(groups.iloc[tr],groups.iloc[va]).size
    meta = hybrid_inference.meta
    near_weight = meta["selected"]["weight"]
    params = legacy["models"]["xgboost"]["fit_params"]
    config = inference.meta["selected"]
    old = joblib.load("artifacts/weighted_xgboost/retrospective_blend.joblib")
    old_weight = old["weight"]
    inner = fit_members(raw,x,y,tr,tr,params,config)
    a,b,_,_ = compare(inner,raw,x,va,tr,old_weight,near_weight)
    w = select(y[va],a,b)
    a,b,near,support = compare(old["members"],raw,x,te,ft,old_weight,near_weight)
    np.testing.assert_array_equal(b,hybrid_inference.predict(raw.iloc[te],source))
    assert np.all(np.isfinite(b)&(b>0))
    metric_differences = {}
    measured = score(y[te],b)
    for name,key in dict(r2="r2",mae="mae",rmse="rmse",median_absolute_error="median",mape_percent="mape",
                         within_5_percent="within5",within_10_percent="within10",within_15_percent="within15",
                         within_20_percent="within20").items():
        metric_differences[name] = measured[name] - meta["test"][key]
    retro = {k:score(y[te],p) for k,p in dict(existing=a,hybrid=b,mixed=blend(a,b,w)).items()}
    for k,value in json.loads(Path("artifacts/weighted_xgboost/evaluation.json").read_text())["retrospective"]["blend"].items():
        np.testing.assert_allclose(retro["existing"][k],value,rtol=1e-6)
    sample = np.random.default_rng(42).choice(len(te),100,replace=False)
    ids = te[sample]
    pieces = hybrid_inference.explain_components(raw.iloc[ids],source)
    base = pieces["base_shap"].sum(axis=1)
    np.testing.assert_allclose(base+pieces["comparable_adjustment"],b[sample],rtol=1e-5,atol=.0005)
    prior_shap = shap(old["members"],raw,x,ids,old_weight)
    sample_index = next((i for i,row in enumerate(sample) if support[row]>0),0)
    local = dict(tree_estimate=float(base[sample_index]),comparable_estimate=float(near[sample[sample_index]])
                 if np.isfinite(near[sample[sample_index]]) else None,
                 close_matches=int(pieces["support"][sample_index]),
                 comparable_adjustment=float(pieces["comparable_adjustment"][sample_index]),
                 prediction=float(b[sample[sample_index]]))
    timeline = pd.DataFrame(dict(date=pd.to_datetime(raw.Date),group=groups))
    dev = timeline.loc[ft].loc[lambda t:t.date.lt(legacy["cutoff"])]
    outputs,intervals = [],[]
    for number,(past,check) in enumerate(folds(dev,4),1):
        dates = np.sort(dev.loc[past,"date"].unique())
        lo,hi = dates[int(.65*len(dates))], dates[int(.83*len(dates))]
        time = timeline.loc[past,"date"]
        fit = past[time.lt(lo)]
        tune = past[time.ge(lo)&time.lt(hi)&~groups.loc[past].isin(groups.iloc[fit])]
        cal = past[time.ge(hi)&~groups.loc[past].isin(groups.iloc[np.r_[fit,tune]])]
        members = fit_members(raw,x,y,fit,fit,params,config)
        p,q = predictions(members,raw,x,tune)
        base_weight = select(y[tune],p,q)
        p,q,_,_ = compare(members,raw,x,tune,fit,base_weight,near_weight)
        mix_weight = select(y[tune],p,q)
        p,q,_,_ = compare(members,raw,x,check,fit,base_weight,near_weight)
        mixed = blend(p,q,mix_weight)
        outputs.append(pd.DataFrame(dict(actual=y[check],existing=p,hybrid=q,mixed=mixed)))
        pcal,qcal,_,_ = compare(members,raw,x,cal,fit,base_weight,near_weight)
        entry = dict(fold=number,n=len(check),fit=len(fit),tune=len(tune),calibration=len(cal),
                     existing_weight=base_weight,hybrid_weight=mix_weight)
        for tag, center, predicted in [("existing",pcal,p),("hybrid",qcal,q),("mixed",blend(pcal,qcal,mix_weight),mixed)]:
            scale = np.maximum(1,center)
            radius = conformal_adjustment(y[cal]/scale,center/scale,center/scale)
            width = radius*np.maximum(1,predicted)
            lower,upper = np.maximum(0,predicted-width),predicted+width
            entry[tag] = dict(radius=radius,covered=int(((y[check]>=lower)&(y[check]<=upper)).sum()),
                              width=float(np.mean(upper-lower)))
        intervals.append(entry)
        print("Forward fold",number,"hybrid share",mix_weight,flush=True)
    df = pd.concat(outputs,ignore_index=True)
    fwd = {k:score(df.actual.to_numpy(),df[k].to_numpy()) for k in ("existing","hybrid","mixed")}
    n = len(df)
    coverage = {k:dict(coverage=sum(f[k]["covered"] for f in intervals)/n,
                       width=sum(f[k]["width"]*f["n"] for f in intervals)/n) for k in fwd}
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(members=old["members"],existing_weight=old_weight,hybrid_weight=w,
                     neighbor_weight=near_weight,reference_indices=ft,dataset_sha256=digest(source)),
                OUT/"retrospective_bundle.joblib",compress=3)
    assert digest(production)==original_hash
    report = dict(retrospective=retro,retrospective_rows=len(te),hybrid_share=w,neighbor_share=near_weight,
                  supplied_metric_differences=metric_differences,comparable_support_rows=int((support>0).sum()),example=local,forward=fwd,forward_rows=n,
                  interval_summary=coverage,folds=intervals,prior_blend_shap=prior_shap,
                  hybrid_max_additivity_error=float(np.max(abs(base+pieces["comparable_adjustment"]-b[sample]))),
                  production_sha256=original_hash,fresh_test=None)
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:report[k] for k in ("retrospective","hybrid_share","forward","interval_summary","example")},indent=2))


if __name__=="__main__":
    run()

