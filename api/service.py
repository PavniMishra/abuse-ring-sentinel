"""Trusted local artifact loader and snapshot scoring service."""
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from graph.build_graph import account_node
from features.feature_engineering import compute_snapshot
from explain.explain_flag import explain
from model.calibration import apply_calibration
from api.monitor import simulate_stream
from functools import lru_cache

class RiskService:
    def __init__(self, cfg, folder):
        self.cfg=cfg
        self.report=json.loads((folder/"evaluation.json").read_text())
        # Never load a pickle from an untrusted upload or remote endpoint.
        bundle=joblib.load(folder/"model.joblib")
        self.model=bundle["estimator"]
        self.columns=bundle["columns"]
        self.calibration=bundle.get("calibration", {"kind":"identity"})
        self.threshold=float(bundle["threshold"])
        self.version=bundle["model_version"]
        self.snapshot=bundle["snapshot"]
        if self.version != self.report["model_version"] or self.snapshot != self.report["serving_snapshot"]:
            raise ValueError("Model and report versions disagree; regenerate and retrain.")
        observed_hash=hashlib.sha256(b"".join((folder/f"{n}.csv").read_bytes()
            for n in ["accounts","transactions","confirmations"])).hexdigest()
        if observed_hash != self.report["input_digest_sha256"]:
            raise ValueError("Observed input files changed since training; retrain before serving.")
        accounts=pd.read_csv(folder/"accounts.csv")
        transactions=pd.read_csv(folder/"transactions.csv")
        confirmations=pd.read_csv(folder/"confirmations.csv")
        snapshot_accounts=accounts[accounts.snapshot==self.snapshot]
        self.observed_accounts=snapshot_accounts.copy()
        self.observed_transactions=transactions[transactions.account_id.isin(snapshot_accounts.account_id)].copy()
        self.observed_confirmations=confirmations.copy()
        self.features,self.evidence,_,self.graph=compute_snapshot(snapshot_accounts,
            transactions[transactions.account_id.isin(snapshot_accounts.account_id)],
            confirmations,self.snapshot,cfg)
        self.features=self.features.set_index("account_id").sort_index()
        saved=pd.read_csv(folder/"serving_features.csv").set_index("account_id").sort_index()
        if not self.features.index.equals(saved.index) or not np.allclose(self.features[self.columns],saved[self.columns]):
            raise ValueError("Serving feature mismatch; regenerate and retrain.")
        self.scores=pd.Series(self.probabilities(self.features),index=self.features.index)
    def probabilities(self, features):
        return apply_calibration(self.model.predict_proba(features[self.columns])[:,1],self.calibration)
    @lru_cache(maxsize=2)
    def stream(self,scenario):
        return simulate_stream(self,scenario)
    def has_account(self,aid):
        return aid in self.features.index
    def result(self,aid):
        values={k:float(v) for k,v in self.features.loc[aid,self.columns].items()}
        score=float(self.scores.loc[aid])
        explanation,signals=explain(values,self.threshold,score)
        ev=self.evidence[aid]
        return {"account_id":aid,"risk_score":score,"threshold":self.threshold,
            "verdict":"review" if score>=self.threshold else "clear",
            "model_version":self.version,"snapshot":self.snapshot,
            "features":values,"explanation":explanation,"signals":signals,
            "evidence_path":ev["path"],"nearest_confirmed_id":ev["nearest_confirmed_id"]}
    def accounts(self,query="",limit=25,offset=0,status="all"):
        ids=[i for i in self.scores.sort_values(ascending=False,kind="stable").index
             if query.lower() in i.lower() and (status=="all" or
               ((self.scores.loc[i]>=self.threshold)==(status=="review")))]
        return {"total":len(ids),"offset":offset,"limit":limit,
            "items":[{"account_id":aid,"risk_score":float(self.scores.loc[aid]),
            "verdict":"review" if self.scores.loc[aid]>=self.threshold else "clear",
            "component_size":int(self.features.loc[aid,"component_size"])} for aid in ids[offset:offset+limit]]}
    def summary(self):
        review=int((self.scores>=self.threshold).sum())
        return {"candidate_count":len(self.features),"review_count":review,"clear_count":len(self.features)-review,
                "model_version":self.version,"threshold":self.threshold,"snapshot":self.snapshot,"synthetic":True}
    def network(self,aid,limit=18):
        """Bounded local view: actual shared attributes and a confirmed-evidence path."""
        focus=account_node(aid)
        evidence=self.evidence[aid]
        confirmed=set(evidence["confirmed_ids"])
        nodes={aid}
        path=evidence["path"]
        path_ids=[p["account_id"] for p in path if p["type"]=="account"]
        nodes.update(path_ids)
        edges={}
        def edge(a,b,relation):
            if a!=b:
                key=tuple(sorted([a,b]))+(relation,)
                edges[key]={"source":a,"target":b,"relation":relation}
        for i in range(0,len(path)-2,2):
            edge(path[i]["account_id"],path[i+2]["account_id"],path[i+1]["type"])
        # Reveal only bounded, observed direct account neighbors, never attribute values.
        hubs=sorted(self.graph[focus],key=lambda h:(self.graph[focus][h]["distance"],h))
        for hub in hubs:
            for neighbor in sorted(self.graph[hub]):
                if neighbor==focus:
                    continue
                nid=neighbor[1]
                if nid not in nodes and len(nodes)>=limit:
                    continue
                nodes.add(nid)
                edge(aid,nid,hub[0])
            if len(nodes)>=limit:
                break
        def describe(nid):
            return {"id":nid,"kind":"focus" if nid==aid else "confirmed" if nid in confirmed else "related",
                    "score":float(self.scores.loc[nid]) if nid in self.scores.index else None}
        return {"focus":aid,"nodes":[describe(n) for n in [aid]+sorted(nodes-{aid})],
                "edges":list(edges.values()),"path":path,"bounded":True,"max_nodes":limit}
