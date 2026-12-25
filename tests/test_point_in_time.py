from copy import deepcopy
import pandas as pd
import pytest
from config import load_config
from data.generate_synthetic_data import generate
from features.feature_engineering import compute_snapshot,build_feature_table
from model.train_model import chronological_split,select_threshold

CFG=load_config()
CUTOFF="2025-01-31"
def observed():
    a=pd.DataFrame([
        dict(account_id="seed",created_at="2025-01-01",observed_at="2025-01-01",is_candidate=0,bank_fp="shared",device_id="d1",ip="p1"),
        dict(account_id="target",created_at="2025-01-05",observed_at="2025-01-05",is_candidate=1,bank_fp="shared",device_id="d2",ip="p2"),
        dict(account_id="future",created_at="2025-02-01",observed_at="2025-02-01",is_candidate=0,bank_fp="shared",device_id="d3",ip="p3")])
    t=pd.DataFrame([dict(account_id="target",timestamp="2025-01-20",amount=100)])
    c=pd.DataFrame([dict(account_id="seed",confirmed_at="2025-01-20")])
    return a,t,c

def test_future_transactions_excluded_and_post_creation():
    a,t,c=observed()
    add=pd.DataFrame([dict(account_id="target",timestamp="2025-02-02",amount=50000),
                      dict(account_id="target",timestamp="2025-01-02",amount=9000)])
    f,_,_,_=compute_snapshot(a,pd.concat([t,add]),c,CUTOFF,CFG)
    assert f.loc[0,"txn_count"]==1 and f.loc[0,"amount_mean"]==100

def test_future_accounts_excluded():
    a,t,c=observed()
    f,_,_,_=compute_snapshot(a,t,c,CUTOFF,CFG)
    assert f.loc[0,"component_size"]==2

def test_future_confirmations_do_not_seed():
    a,t,c=observed()
    c.loc[0,"confirmed_at"]="2025-02-01"
    f,ev,_,_=compute_snapshot(a,t,c,CUTOFF,CFG)
    assert f.loc[0,"reachable_within_cutoff"]==0
    assert not ev["target"]["path"]

def test_candidate_confirmation_cannot_create_self_seed():
    a,t,c=observed()
    c=pd.concat([c,pd.DataFrame([dict(account_id="target",confirmed_at="2025-01-21")])])
    f,ev,_,_=compute_snapshot(a,t,c,CUTOFF,CFG)
    assert f.loc[0,"distance_to_fraud"]==pytest.approx(1)
    assert ev["target"]["nearest_confirmed_id"]=="seed"

def test_label_changes_do_not_change_features():
    a,t,c=observed()
    x,_,_,_=compute_snapshot(a.assign(is_fraud=[0,1,0]),t,c,CUTOFF,CFG)
    y,_,_,_=compute_snapshot(a.assign(is_fraud=[1,0,1]),t,c,CUTOFF,CFG)
    pd.testing.assert_frame_equal(x,y)

def test_generator_is_reproducible(tmp_path):
    generate(CFG,tmp_path/"a",count=100)
    generate(CFG,tmp_path/"b",count=100)
    for n in ["accounts","transactions","confirmations","labels"]:
        assert (tmp_path/"a"/f"{n}.csv").read_bytes()==(tmp_path/"b"/f"{n}.csv").read_bytes()

def test_feature_engineering_never_reads_labels(tmp_path):
    generate(CFG,tmp_path,count=100)
    first=build_feature_table(CFG,tmp_path)
    (tmp_path/"labels.csv").unlink()
    second=build_feature_table(CFG,tmp_path)
    pd.testing.assert_frame_equal(first,second)

def test_chronological_split_disjoint():
    frame=pd.DataFrame({"snapshot":["a","a","b","b","c","c"],"account_id":list("123456"),"is_fraud":[0,1]*3})
    train,val,test=chronological_split(frame,CFG)
    assert train.snapshot.max()<val.snapshot.min()<test.snapshot.min()
    frame.loc[4,"account_id"]="1"
    with pytest.raises(ValueError,match="overlap"):chronological_split(frame,CFG)

def test_validation_threshold_prefers_minimum_cost():
    # At threshold 0.4, both positives are caught and both negatives remain below it.
    cost={"false_positive_cost_inr":450,"false_negative_cost_inr":3200}
    assert select_threshold([0,0,1,1],[.1,.2,.4,.8],cost)==pytest.approx(.4)
