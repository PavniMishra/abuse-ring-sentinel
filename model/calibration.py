"""Validation-only probability calibration and reliability metrics."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss, log_loss

def logit(prob):
    p=np.clip(np.asarray(prob,dtype=float),1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)

def apply_calibration(prob, mapping):
    raw=np.asarray(prob,dtype=float)
    if not mapping or mapping.get("kind")!="sigmoid":
        return raw
    z=np.clip(mapping["slope"]*logit(raw).ravel()+mapping["intercept"],-40,40)
    return 1/(1+np.exp(-z))

def probability_metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    bins=[];ece=0.0
    for i in range(10):
        lo=i/10;hi=(i+1)/10
        mask=(p>=lo)&((p<hi) if i<9 else (p<=hi))
        if mask.any():
            predicted=float(p[mask].mean());observed=float(y[mask].mean());n=int(mask.sum())
            ece+=n/len(y)*abs(predicted-observed)
            bins.append({"lower":lo,"upper":hi,"n":n,"predicted":predicted,"observed":observed})
    return {"brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),"ece_10":float(ece),"bins":bins}

def fit_calibration(y,p,seed=42):
    """Fit on one stratified validation half; select on disjoint other half."""
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if min(np.bincount(y,minlength=2))<2 or len(y)<8:
        return {"kind":"identity","reason":"Insufficient validation positives/negatives"},np.arange(len(y)),{"fit_n":0,"selection_n":len(y)}
    fit,select=train_test_split(np.arange(len(y)),test_size=.5,random_state=seed,stratify=y)
    model=LogisticRegression(random_state=seed).fit(logit(p[fit]),y[fit])
    candidate={"kind":"sigmoid","slope":float(model.coef_[0,0]),"intercept":float(model.intercept_[0])}
    raw=probability_metrics(y[select],p[select])
    calibrated=probability_metrics(y[select],apply_calibration(p[select],candidate))
    selected=candidate if candidate["slope"]>0 and calibrated["brier"]<raw["brier"] else {"kind":"identity","reason":"Sigmoid did not improve disjoint validation Brier score or slope was non-positive"}
    return selected,select,{"fit_n":len(fit),"selection_n":len(select),"raw":raw,"sigmoid":calibrated,"candidate":candidate}
