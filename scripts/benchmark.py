"""Reproduce local graph scaling and API latency measurements.

API timings are in-process Flask test-client requests, not network load tests.
The shared-attribute clique edge count is calculated, not allocated.
"""
import json
from pathlib import Path
import platform
import statistics
import tempfile
import time
import shutil
import numpy as np
import pandas as pd
from config import load_config,artifact_dir
from graph.build_graph import build_graph
from graph.ring_detection import distance_to_fraud_v2
from demo.app import create_app

def graph_benchmark(cfg):
    rows=[]
    for n in (1000,5000,10000):
        accounts=pd.DataFrame({"account_id":[f"account{i}" for i in range(n)],"bank_fp":[None]*n,
                               "device_id":[None]*n,"ip":["shared_public_ip"]*n})
        construction,search=[],[]
        for _ in range(3):
            start=time.perf_counter()
            g=build_graph(accounts,cfg)
            construction.append((time.perf_counter()-start)*1000)
            start=time.perf_counter()
            result=distance_to_fraud_v2(g,{"account0"},cfg["graph"]["max_dijkstra_distance"])
            search.append((time.perf_counter()-start)*1000)
        rows.append({"accounts":n,"incidence_edges":g.number_of_edges(),
                     "pairwise_clique_edges_calculated":n*(n-1)//2,
                     "graph_build_median_ms":round(statistics.median(construction),3),
                     "multi_source_search_median_ms":round(statistics.median(search),3),
                     "reachable_accounts":sum(r["reachable_within_cutoff"] for r in result.values())})
    return rows

def api_benchmark(cfg,source):
    # Fresh temporary copy prevents benchmark requests from polluting a user's audit DB.
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for name in ("accounts.csv","transactions.csv","confirmations.csv","serving_features.csv",
                     "model.joblib","evaluation.json"):
            shutil.copyfile(source/name,folder/name)
        app=create_app(cfg,folder)
        client=app.test_client()
        accounts=client.get("/api/accounts?limit=100").json["items"]
        for _ in range(10):client.get("/api/score/"+accounts[0]["account_id"])
        stats={}
        for mode,count in [("preview_get",200),("record_post",100)]:
            samples=[]
            for i in range(count):
                account=accounts[i%len(accounts)]["account_id"]
                start=time.perf_counter()
                response=client.get("/api/score/"+account) if mode=="preview_get" else client.post("/api/score",json={"account_id":account})
                samples.append((time.perf_counter()-start)*1000)
                assert response.status_code==200
            stats[mode]={"requests":count,"success":count,"p50_ms":round(float(np.percentile(samples,50)),3),
                         "p95_ms":round(float(np.percentile(samples,95)),3)}
        assert len(client.get("/api/audit?limit=100").json["items"])==100
        return stats

def main():
    cfg=load_config()
    folder=artifact_dir(cfg)
    report={"graph":graph_benchmark(cfg),"api":api_benchmark(cfg,folder),
            "environment":{"python":platform.python_version(),"platform":platform.system(),"machine":platform.machine()},
            "scope":"Local synthetic benchmark; three graph repeats per size, cached snapshot prediction, no network overhead."}
    (folder/"benchmark.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
