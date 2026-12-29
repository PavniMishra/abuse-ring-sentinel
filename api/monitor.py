"""Bounded deterministic transaction replay; never modifies the source/audit store."""
import numpy as np
import pandas as pd
from features.feature_engineering import compute_snapshot

MONITORED=("txn_count","txn_count_24h","amount_mean","risk_score")

def psi(reference,current):
    """PSI using reference quantiles and additive smoothing (0.5 count/bin)."""
    a=np.asarray(reference,dtype=float);b=np.asarray(current,dtype=float)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("PSI requires finite nonempty samples.")
    cuts=np.unique(np.quantile(a,np.linspace(0,1,11)))
    if len(cuts)==1:
        x=cuts[0];epsilon=max(1e-7,abs(x)*1e-7);cuts=np.array([x-epsilon,x+epsilon])
    bins=len(cuts)+1
    count=lambda v:np.bincount(np.searchsorted(cuts,v,side="right"),minlength=bins)+.5
    x=count(a);y=count(b);x=x/x.sum();y=y/y.sum()
    return float(np.sum((y-x)*np.log(y/x)))

def simulate_stream(service,scenario):
    if scenario not in {"steady","surge"}:
        raise ValueError("Unknown scenario.")
    rng=np.random.default_rng(20261229)
    ids=service.features.index.to_numpy()
    cutoff=pd.Timestamp(service.snapshot,tz="UTC")
    tx=service.observed_transactions.copy()
    base=service.features.copy();base["risk_score"]=service.scores
    frames=[]
    surge_pool=rng.choice(ids,size=min(25,len(ids)),replace=False)
    previous=service.scores.copy()
    for step in range(1,7):
        event_time=cutoff+pd.Timedelta(minutes=step*30)
        n=10 if scenario=="steady" else 60
        # A surge concentrates simulated events among 25 randomly chosen accounts.
        pool=ids if scenario=="steady" else surge_pool
        incoming=[]
        for i in range(n):
            aid=str(rng.choice(pool))
            amount=round(float(rng.lognormal(6.6 if scenario=="steady" else 9.5,.5)),2)
            incoming.append({"event_id":f"SIM-{step:02}-{i:03}","account_id":aid,"timestamp":event_time.isoformat(),"amount":amount})
        tx=pd.concat([tx,pd.DataFrame(incoming)],ignore_index=True)
        current,_,_,_=compute_snapshot(service.observed_accounts,tx,service.observed_confirmations,event_time,service.cfg)
        current=current.set_index("account_id").sort_index()
        current["risk_score"]=service.probabilities(current)
        shifts={k:psi(base[k],current[k]) for k in MONITORED}
        delta=current.risk_score-previous
        changed=delta.abs().sort_values(ascending=False,kind="stable").head(8).index
        frames.append({"step":step,"timestamp":event_time.isoformat(),"events":incoming[:8],"event_count":n,
            "review_count":int((current.risk_score>=service.threshold).sum()),"mean_risk":float(current.risk_score.mean()),
            "psi":shifts,"alert":any(v>=.25 for v in shifts.values()),
            "changed":[{"account_id":str(i),"previous":float(previous.loc[i]),"current":float(current.loc[i,"risk_score"]),"delta":float(delta.loc[i])} for i in changed]})
        previous=current.risk_score.copy()
    return {"scenario":scenario,"synthetic":True,"model_version":service.version,"reference":"original serving snapshot",
        "alert_threshold":.25,"step_count":len(frames),"baseline_review_count":int((service.scores>=service.threshold).sum()),
        "baseline_mean_risk":float(service.scores.mean()),"frames":frames}
