"""Deterministic, observed-evidence explanations; do not assert guilt or causality."""

def explain(features, threshold, score):
    signals=[]
    if features["confirmed_in_component"] > 0:
        signals.append(f"{int(features['confirmed_in_component'])} previously confirmed account(s) in the strong-link component")
    if features["reachable_within_cutoff"]:
        signals.append(f"weighted graph distance {features['distance_to_fraud']:.2f} to historical confirmed evidence")
    if features["component_size"] > 1:
        signals.append(f"{int(features['component_size'])} accounts in the strong-link component")
    if features["is_new_account"]:
        signals.append(f"account age {features['account_age_days']:.1f} days")
    if features["txn_count_24h"] > 0:
        signals.append(f"{int(features['txn_count_24h'])} observed transactions in the last 24 hours")
    action = "Review recommended" if score >= threshold else "Below the review threshold"
    evidence = "; ".join(signals) if signals else "no notable rule-based indicators in the captured graph or account history"
    return f"{action}. Observed indicators: {evidence}. Indicators are not proof of wrongdoing.", signals
