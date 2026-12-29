"""HTTP API with validated inputs, meaningful errors, and auditable POST scoring."""
import re
from flask import Blueprint, jsonify, request

ID=re.compile(r"^acc_[0-9]{7}$")

def make_api(service,audit):
    api=Blueprint("api",__name__)
    def err(message,status=400):
        return jsonify({"error":message}),status
    def valid_account(aid):
        return isinstance(aid,str) and bool(ID.fullmatch(aid))
    def bounded_int(name,default,lower,upper):
        raw=request.args.get(name,str(default))
        try:
            value=int(raw)
        except (TypeError,ValueError):
            raise ValueError(f"{name} must be an integer")
        if not lower<=value<=upper:
            raise ValueError(f"{name} must be between {lower} and {upper}")
        return value
    @api.get("/health")
    def health():
        return jsonify({"status":"ready","model_version":service.version,"snapshot":service.snapshot})
    @api.get("/stream")
    def stream():
        scenario=request.args.get("scenario","steady")
        if scenario not in {"steady","surge"}:
            return err("Unknown replay scenario")
        return jsonify(service.stream(scenario))
    @api.get("/summary")
    def summary():
        return jsonify(service.summary())
    @api.get("/metrics")
    def evaluation():
        return jsonify(service.report)
    @api.get("/accounts")
    def accounts():
        try:
            limit=bounded_int("limit",25,1,100)
            offset=bounded_int("offset",0,0,100_000)
        except ValueError as e:
            return err(str(e))
        query=request.args.get("q","").strip()
        status=request.args.get("status","all")
        if len(query)>32 or status not in {"all","review","clear"}:
            return err("Invalid search or status filter")
        return jsonify(service.accounts(query,limit,offset,status))
    @api.get("/score/<aid>")
    def preview(aid):
        if not valid_account(aid):
            return err("Invalid account identifier")
        if not service.has_account(aid):
            return err("Account not found in current snapshot",404)
        return jsonify(service.result(aid))
    @api.post("/score")
    def score():
        if not request.is_json:
            return err("Content-Type must be application/json",415)
        body=request.get_json(silent=True)
        if not isinstance(body,dict) or not valid_account(body.get("account_id")):
            return err("Expected account_id in acc_0000000 format")
        aid=body["account_id"]
        if not service.has_account(aid):
            return err("Account not found in current snapshot",404)
        response=service.result(aid)
        response["audit_event"]=audit.append(response)
        return jsonify(response)
    @api.get("/network/<aid>")
    def network(aid):
        if not valid_account(aid):
            return err("Invalid account identifier")
        if not service.has_account(aid):
            return err("Account not found in current snapshot",404)
        return jsonify(service.network(aid))
    @api.get("/audit")
    def audit_history():
        try:
            limit=bounded_int("limit",20,1,100)
        except ValueError as e:
            return err(str(e))
        aid=request.args.get("account_id")
        if aid is not None and not valid_account(aid):
            return err("Invalid account identifier")
        return jsonify({"items":audit.recent(limit,aid)})
    return api
