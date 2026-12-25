"""Point-in-time features. No target labels are accepted by this module."""
import math
import pandas as pd
from graph.build_graph import build_graph, account_node
from graph.ring_detection import run_all

TRANSACTION_FEATURES = [
    "account_age_days", "is_new_account", "txn_count", "amount_mean",
    "amount_std", "amount_max", "velocity_per_day", "txn_count_24h",
]
STRONG_GRAPH_FEATURES = ["component_size", "confirmed_in_component"]
GRAPH_FEATURES = STRONG_GRAPH_FEATURES + ["distance_to_fraud", "reachable_within_cutoff"]
FEATURE_COLUMNS = TRANSACTION_FEATURES + GRAPH_FEATURES


def compute_snapshot(accounts, transactions, confirmations, as_of, cfg):
    """Return candidate features, display evidence, and two observed graphs.

    Only entity observations and transactions available by as_of are included.
    Only confirmations dated by as_of on non-candidates can be seed sources.
    Unknown/invalid timestamps fail closed rather than silently leaking inputs.
    """
    cutoff = pd.Timestamp(as_of, tz="UTC") if pd.Timestamp(as_of).tzinfo is None else pd.Timestamp(as_of).tz_convert("UTC")
    a = accounts.copy()
    a["created_at"] = pd.to_datetime(a["created_at"], utc=True, errors="raise", format="mixed")
    a["observed_at"] = pd.to_datetime(a["observed_at"], utc=True, errors="raise", format="mixed")
    a = a[(a.created_at <= cutoff) & (a.observed_at <= cutoff)].copy()
    if a.account_id.duplicated().any():
        raise ValueError("Account IDs must be unique within a snapshot.")
    candidates = a[a.is_candidate == 1].copy()
    if candidates.empty:
        raise ValueError("Snapshot has no observed candidates.")
    c = confirmations.copy()
    c["confirmed_at"] = pd.to_datetime(c.confirmed_at, utc=True, errors="raise", format="mixed")
    known = set(c.loc[c.confirmed_at <= cutoff, "account_id"]) & set(a.loc[a.is_candidate == 0, "account_id"])
    if set(candidates.account_id) & known:
        raise ValueError("Candidates and prior confirmations must be disjoint.")
    t = transactions.copy()
    t["timestamp"] = pd.to_datetime(t.timestamp, utc=True, errors="raise", format="mixed")
    t = t.merge(a[["account_id","created_at"]], on="account_id", how="inner", validate="many_to_one")
    lookback = pd.Timedelta(days=cfg["features"]["lookback_days"])
    t = t[(t.timestamp <= cutoff) & (t.timestamp >= cutoff - lookback) & (t.timestamp >= t.created_at)]
    t = t[t.amount >= 0]
    grouped = t.groupby("account_id").amount.agg(txn_count="size", amount_mean="mean",
                                                  amount_std="std", amount_max="max")
    recent = t[t.timestamp >= cutoff - pd.Timedelta(days=1)].groupby("account_id").size().rename("txn_count_24h")
    base = candidates[["account_id","created_at"]].set_index("account_id")
    base = base.join(grouped).join(recent)
    base["account_age_days"] = (cutoff - base.created_at).dt.total_seconds() / 86400
    base["is_new_account"] = (base.account_age_days <= cfg["features"]["new_account_days"]).astype(int)
    base[list(grouped.columns)+["txn_count_24h"]] = base[list(grouped.columns)+["txn_count_24h"]].fillna(0)
    base["velocity_per_day"] = base.txn_count / base.account_age_days.clip(lower=1, upper=cfg["features"]["lookback_days"])
    strong = build_graph(a, cfg, cfg["graph"]["strong_min_weight"])
    full = build_graph(a, cfg)
    graph_features = run_all(strong, full, known, cfg["graph"]["max_dijkstra_distance"])
    cutoff_distance = cfg["graph"]["max_dijkstra_distance"]
    evidence = {}
    confirmed_ids = sorted(known)
    for aid in base.index:
        g = graph_features[aid]
        for key in GRAPH_FEATURES:
            val = g[key]
            if key == "distance_to_fraud" and not math.isfinite(val):
                val = cutoff_distance + 1  # finite sentinel; reachability remains explicit
            base.loc[aid,key] = float(val)
        evidence[aid] = {"path": g["path"], "nearest_confirmed_id": g["nearest_confirmed_id"],
                         "reachable": g["reachable_within_cutoff"],
                         "confirmed_ids": confirmed_ids}
    frame = base[FEATURE_COLUMNS].astype(float).reset_index()
    frame["snapshot"] = cutoff.strftime("%Y-%m-%d")
    return frame, evidence, strong, full


def build_feature_table(cfg, data_dir):
    accounts = pd.read_csv(data_dir / "accounts.csv")
    transactions = pd.read_csv(data_dir / "transactions.csv")
    confirmations = pd.read_csv(data_dir / "confirmations.csv")
    frames = []
    for snapshot, rows in accounts.groupby("snapshot", sort=True):
        # Account populations are explicitly snapshot-scoped; candidate labels never load here.
        frame, _, _, _ = compute_snapshot(rows, transactions[transactions.account_id.isin(rows.account_id)],
                                           confirmations, snapshot, cfg)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
