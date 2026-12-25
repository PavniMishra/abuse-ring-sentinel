"""Generate reproducible chronological fraud investigation snapshots.

Feature inputs, historically confirmed seed records, and target labels are separate
tables. Dates, identifiers and random draws are deterministic for a fixed seed.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import random
import pandas as pd
from config import load_config, artifact_dir


def generate(cfg, out: Path, seed=None, count=None):
    d = cfg["data"]
    rng = random.Random(d["random_seed"] if seed is None else seed)
    n = count or d["candidates_per_snapshot"]
    if n < 100:
        raise ValueError("Use at least 100 candidates per snapshot.")
    n_fraud = max(2, round(n * d["fraud_rate"]))
    accounts, transactions, confirmations, labels = [], [], [], []
    serial = 0

    def identifier(prefix):
        nonlocal serial
        serial += 1
        return f"{prefix}_{serial:07d}"

    for snapshot in d["snapshots"]:
        as_of = datetime.fromisoformat(snapshot).replace(tzinfo=timezone.utc)
        # All identifiers are synthetic. Snapshot populations are disjoint.
        public_ips = [identifier("public_ip") for _ in range(max(12, n // 35))]
        common_devices = [identifier("shared_device") for _ in range(max(10, n // 70))]
        households = [identifier("household") for _ in range(max(15, n // 40))]
        historical = []
        seed_count = d["seed_accounts_per_snapshot"]
        for _ in range(seed_count):
            aid = identifier("acc")
            bank, device, ip = identifier("bank"), identifier("device"), identifier("ip")
            created = as_of - timedelta(days=rng.randint(60, 300))
            accounts.append(dict(account_id=aid, snapshot=snapshot,
                created_at=created.isoformat(), observed_at=(as_of-timedelta(days=15)).isoformat(),
                bank_fp=bank, device_id=device, ip=ip, is_candidate=0))
            confirmations.append(dict(account_id=aid,
                confirmed_at=(as_of-timedelta(days=rng.randint(3, 14))).isoformat()))
            historical.append((bank, device, ip))

        records = []
        tight = round(n_fraud * d["tight_ring_fraction"])
        # Strong rings overlap previously confirmed evidence only probabilistically.
        while tight > 0:
            size = min(tight, rng.randint(3, 6))
            bank, device, ip = rng.choice(historical) if rng.random() < 0.72 else (
                identifier("bank"), identifier("device"), identifier("ip"))
            for _ in range(size):
                records.append((1, "tight", bank,
                    device if rng.random() < .75 else identifier("device"),
                    ip if rng.random() < .5 else rng.choice(public_ips)))
            tight -= size
        for _ in range(n_fraud - round(n_fraud * d["tight_ring_fraction"])):
            # Weak links often connect to a previously confirmed account, but not always.
            ip = rng.choice(historical)[2] if rng.random() < .76 else rng.choice(public_ips)
            records.append((1, "distributed", identifier("bank"), identifier("device"), ip))
        for _ in range(n - n_fraud):
            # Legitimate accounts can share households/devices/IPs and look unusual.
            bank = rng.choice(households) if rng.random() < .17 else identifier("bank")
            device = rng.choice(common_devices) if rng.random() < .15 else identifier("device")
            ip = rng.choice(public_ips) if rng.random() < .35 else identifier("ip")
            if rng.random() < .065:
                ip = rng.choice(historical)[2]
            if rng.random() < .015:
                bank = rng.choice(historical)[0]
            records.append((0, "legitimate", bank, device, ip))
        rng.shuffle(records)
        for label, pattern, bank, device, ip in records:
            aid = identifier("acc")
            # Overlapping feature distributions intentionally prevent perfect rules.
            recent = rng.random() < (.43 if label else .12)
            age = rng.uniform(1, 14) if recent else rng.uniform(15, 365)
            created = as_of - timedelta(days=age)
            accounts.append(dict(account_id=aid, snapshot=snapshot,
                created_at=created.isoformat(), observed_at=created.isoformat(),
                bank_fp=bank, device_id=device, ip=ip, is_candidate=1))
            labels.append(dict(account_id=aid, snapshot=snapshot, is_fraud=label, pattern=pattern))
            velocity = d["mean_transactions"] + (5 if label and rng.random() < .55 else 0)
            if not label and rng.random() < .12:
                velocity += 7
            txn_count = max(0, round(rng.gauss(velocity, 5)))
            base = rng.uniform(150, 5000)
            for _ in range(txn_count):
                timestamp = as_of - timedelta(days=rng.uniform(0, min(age, 30)))
                amount = max(10, rng.gauss(base, base * (.6 if label else .42)))
                transactions.append(dict(txn_id=identifier("txn"), account_id=aid,
                    timestamp=timestamp.isoformat(), amount=round(amount,2)))

    out.mkdir(parents=True, exist_ok=True)
    for name, records in [("accounts",accounts), ("transactions",transactions),
                          ("confirmations",confirmations),("labels",labels)]:
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
    print(f"Generated {len(labels):,} candidates, {len(confirmations):,} historical seed records, "
          f"{len(transactions):,} transactions across {len(d['snapshots'])} snapshots.")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, help="Number of candidate accounts per snapshot")
    args = parser.parse_args()
    cfg = load_config()
    generate(cfg, artifact_dir(cfg), seed=args.seed, count=args.count)
