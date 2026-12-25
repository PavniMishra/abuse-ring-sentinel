import math
import pandas as pd
import pytest
from config import load_config
from graph.build_graph import build_graph,account_node
from graph.ring_detection import connected_components_v1,distance_to_fraud_v2,run_all

CFG=load_config()
def frame():
    return pd.DataFrame([
        {"account_id":"seed","bank_fp":"bank1","device_id":"dev1","ip":"shared"},
        {"account_id":"tight","bank_fp":"bank1","device_id":"dev2","ip":"other"},
        {"account_id":"weak","bank_fp":"bank2","device_id":"dev3","ip":"shared"},
        {"account_id":"isolated","bank_fp":"bank3","device_id":"dev4","ip":"unique"},
    ])

def test_graph_ignores_ground_truth_column():
    a=frame()
    first=build_graph(a.assign(is_fraud=[1,0,0,1]),CFG)
    second=build_graph(a.assign(is_fraud=[0,1,1,0]),CFG)
    assert sorted(first.edges(data=True))==sorted(second.edges(data=True))
    assert all("is_fraud" not in attrs for _,attrs in first.nodes(data=True))

def test_connected_components_only_strong_signals():
    strong=build_graph(frame(),CFG,.5)
    c=connected_components_v1(strong,{"seed"})
    assert c["tight"]["component_size"]==2
    assert c["tight"]["confirmed_in_component"]==1
    assert c["seed"]["confirmed_in_component"]==0
    assert c["weak"]["component_size"]==1

def test_weighted_distance_and_path():
    full=build_graph(frame(),CFG)
    result=distance_to_fraud_v2(full,{"seed"},8)
    assert result["tight"]["distance_to_fraud"]==pytest.approx(1)
    assert result["weak"]["distance_to_fraud"]==pytest.approx(1/.3)
    assert result["weak"]["nearest_confirmed_id"]=="seed"
    assert [p["type"] for p in result["weak"]["path"]]==["account","ip","account"]
    assert result["isolated"]["distance_to_fraud"]==math.inf

def test_cutoff_and_zero_seeds():
    full=build_graph(frame(),CFG)
    assert distance_to_fraud_v2(full,{"seed"},2)["weak"]["reachable_within_cutoff"] is False
    assert all(not r["reachable_within_cutoff"] for r in distance_to_fraud_v2(full,set()).values())

def test_nonexistent_seed_ignored():
    assert distance_to_fraud_v2(build_graph(frame(),CFG),{"missing"})["weak"]["nearest_confirmed_id"] is None

def test_run_all_preserves_weak_signal():
    a=frame()
    r=run_all(build_graph(a,CFG,.5),build_graph(a,CFG),{"seed"})
    assert r["weak"]["component_size"]==1 and r["weak"]["reachable_within_cutoff"]

def test_compact_high_degree_bucket():
    n=1500
    a=pd.DataFrame({"account_id":[f"a{i}" for i in range(n)],"ip":["shared"]*n,
        "bank_fp":[None]*n,"device_id":[None]*n})
    graph=build_graph(a,CFG)
    assert graph.number_of_edges()==n
    assert graph.number_of_nodes()==n+1
    assert distance_to_fraud_v2(graph,{"a0"})["a1499"]["distance_to_fraud"]==pytest.approx(1/.3)

def test_blank_attributes_do_not_create_false_edges():
    a=pd.DataFrame({"account_id":["a","b"],"ip":[""," "],"bank_fp":[None,None],"device_id":[None,None]})
    assert build_graph(a,CFG).number_of_edges()==0

def test_empty_graph():
    assert distance_to_fraud_v2(build_graph(frame().iloc[:0],CFG),set())=={}
