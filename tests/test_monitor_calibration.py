import numpy as np
from model.calibration import apply_calibration,fit_calibration,probability_metrics
from api.monitor import psi
def test_calibration_finite_monotonic_and_metrics():
    p=np.linspace(0,1,100)
    result=apply_calibration(p,{"kind":"sigmoid","slope":.8,"intercept":-.4})
    assert np.isfinite(result).all() and np.all(np.diff(result)>=0)
    assert (result>0).all() and (result<1).all()
    m=probability_metrics(np.r_[np.zeros(50),np.ones(50)],result)
    assert 0<=m["brier"]<=1 and sum(b["n"] for b in m["bins"])==100
def test_calibration_split_and_tiny_fallback():
    y=np.tile([0,1],30);p=np.linspace(.01,.99,len(y))
    mapping,select,report=fit_calibration(y,p)
    assert len(select)==30 and report["fit_n"]==30
    assert mapping["kind"] in {"identity","sigmoid"}
    assert fit_calibration([0,0,1],[.1,.2,.9])[0]["kind"]=="identity"
def test_psi_identical_and_shifted_distributions():
    ref=np.linspace(0,1,1000)
    assert psi(ref,ref)==0
    assert psi(ref,ref+3)>.25
    assert psi(np.ones(100),np.ones(100))==0
