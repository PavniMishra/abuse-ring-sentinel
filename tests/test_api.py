import json
from copy import deepcopy
import pytest
from config import load_config
from data.generate_synthetic_data import generate
from model.train_model import train
from demo.app import create_app

@pytest.fixture(scope="module")
def app(tmp_path_factory):
    folder=tmp_path_factory.mktemp("sentinel")
    cfg=deepcopy(load_config())
    cfg["model"]["n_estimators"]=12
    generate(cfg,folder,count=100)
    report=train(cfg,folder)
    assert report["splits"]["train"]["candidates"]==300
    assert report["splits"]["test"]["candidates"]==100
    # Serving must work with ground-truth labels completely absent.
    (folder/"labels.csv").unlink()
    app=create_app(cfg,folder)
    app.config.update(TESTING=True)
    return app

@pytest.fixture
def client(app):
    return app.test_client()

def account(client):
    return client.get("/api/accounts?limit=1").json["items"][0]["account_id"]

def test_dashboard_and_health(client):
    assert client.get("/").status_code==200
    assert client.get("/api/health").json["status"]=="ready"

def test_summary_counts(client):
    s=client.get("/api/summary").json
    assert s["candidate_count"]==s["review_count"]+s["clear_count"]==100

def test_query_validation(client):
    for q in ["limit=oops","limit=1000","offset=-2","status=bad","q="+"x"*40]:
        assert client.get("/api/accounts?"+q).status_code==400

def test_search_and_pagination(client):
    aid=account(client)
    assert client.get("/api/accounts?q="+aid).json["total"]==1
    assert len(client.get("/api/accounts?limit=3&offset=4").json["items"])==3

def test_score_validation(client):
    assert client.post("/api/score",data="oops").status_code==415
    assert client.post("/api/score",json=[]).status_code==400
    assert client.post("/api/score",json={"account_id":"../data"}).status_code==400
    assert client.post("/api/score",json={"account_id":"acc_9999999"}).status_code==404

def test_score_preview_and_record(client):
    aid=account(client)
    before=len(client.get("/api/audit?limit=100").json["items"])
    p=client.get("/api/score/"+aid)
    assert p.status_code==200 and 0<=p.json["risk_score"]<=1
    assert len(client.get("/api/audit?limit=100").json["items"])==before
    result=client.post("/api/score",json={"account_id":aid})
    assert result.status_code==200 and result.json["risk_score"]==p.json["risk_score"]
    audit=client.get("/api/audit?account_id="+aid).json["items"]
    assert audit[0]["id"]==result.json["audit_event"]["id"]
    assert audit[0]["model_version"]==result.json["model_version"]
    assert "is_fraud" not in result.json["features"]

def test_network_bound_and_privacy(client):
    aid=account(client)
    n=client.get("/api/network/"+aid).json
    assert aid==n["focus"] and len(n["nodes"])<=n["max_nodes"]
    assert all(e["relation"] in {"bank_fp","device_id","ip"} for e in n["edges"])
    assert not any("bank_fp" in node for node in n["nodes"])

def test_metrics_have_same_heldout_population(client):
    r=client.get("/api/metrics").json
    assert r["synthetic"] is True
    assert all(v["test"]["n"]==100 for v in r["variants"].values())

def test_payload_limit_and_headers(client):
    assert client.post("/api/score",json={"account_id":"x"*5000}).status_code==413
    assert client.get("/api/summary").headers["Cache-Control"]=="no-store"
    assert "'self'" in client.get("/").headers["Content-Security-Policy"]

def test_simulated_stream_is_bounded_and_does_not_mutate_snapshot(client):
    baseline=client.get("/api/summary").json
    assert client.get("/api/stream?scenario=invalid").status_code==400
    result=client.get("/api/stream?scenario=surge")
    assert result.status_code==200
    r=result.json
    assert r["synthetic"] and len(r["frames"])==6
    assert all(f["event_count"]==60 and len(f["events"])<=8 and len(f["changed"])<=8 for f in r["frames"])
    assert all(v>=0 for f in r["frames"] for v in f["psi"].values())
    assert client.get("/api/summary").json==baseline
    assert client.get("/api/stream?scenario=surge").json==r
def test_calibrated_serving_metrics(client):
    c=client.get("/api/metrics").json["calibration"]
    assert c["validation"]["fit_n"]+c["validation"]["selection_n"]==100
    assert c["selected"]["kind"] in {"sigmoid","identity"}
    assert c["serving_threshold"]==client.get("/api/summary").json["threshold"]
