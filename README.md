# Abuse-Ring Sentinel

**Graph-based fraud risk investigation engine** · Razorpay AI Buildathon project, evolved into a reproducible ML engineering portfolio project.

Abuse-Ring Sentinel ranks synthetic account profiles for human review by combining transaction behavior with observed shared device, IP and bank-attribute relationships. It exposes a Flask REST API and an investigation dashboard showing model scores, graph evidence, model evaluation and previously recorded decisions.

> This is a decision-support prototype evaluated on **synthetic data**. It is not a production fraud-control system; a score or an association is not proof of fraud. No payment, account restriction or other enforcement action is taken.

[Try the public investigation console](https://pavnimishra.github.io/abuse-ring-sentinel/) — static synthetic-data demo with precomputed model outputs and browser-local audit records.

## Quick start

Use Python 3.12. Run commands from the repository root.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m data.generate_synthetic_data
python -m model.train_model
python -m model.evaluate
python -m pytest tests -q
python -m demo.app
```

Open **http://127.0.0.1:5000**. Choose an account from the queue, inspect the evidence, and select **Record review score** to write a new audit entry. The dashboard's Model evaluation and Audit trail tabs are populated by actual API results. No API key is needed.

The first two pipeline commands generate all datasets, model artifacts and evaluation results in `artifacts/`. The serving API does not read target labels. Artifacts from this version are regenerated locally; do not reuse the older model pickle or feature CSV.

Configuration lives in `config.yaml`. Choose a different synthetic random seed or cohort size:

```bash
python -m data.generate_synthetic_data --seed 43 --count 1000
python -m model.train_model
```

Use the default seed 42 to reproduce the committed reference results. Use a separate folder via the `SENTINEL_ARTIFACT_DIR` environment variable to keep experiments isolated.

## Demo preview

![Investigation dashboard displaying a synthetic account and its observed network](docs/dashboard.png)

[View the model evaluation dashboard](docs/model-evaluation.png).

## Architecture

```mermaid
flowchart LR
    A[Point-in-time account observations] --> F[Feature builder]
    T[Historical transaction events] --> F
    C[Time-stamped prior confirmations] --> G[Account–attribute graph]
    A --> G
    G --> F
    F --> S[Chronological train / validation / test split]
    L[Separate outcome labels] --> S
    S --> M[Random Forest variants]
    M --> V[Validation-only threshold optimization]
    V --> E[Untouched final test metrics]
    M --> P[Versioned combined model]
    E --> R[Evaluation report]
    P --> API[Flask REST service]
    F --> API
    API --> UI[Investigation dashboard]
    API --> DB[(SQLite audit trail)]
```

### Why the graph is compact

A traditional account-pair graph creates a clique for every shared attribute. With k accounts sharing an IP this creates k(k-1)/2 edges. The upgraded graph represents accounts and shared attributes as separate nodes, with k incidence edges for that bucket. The two half-cost edges between two accounts preserve the original reciprocal-strength distance: a bank fingerprint is a stronger signal than a device, which is stronger than an IP.

Connected components use only strong links (bank/device) to compute candidate component size and count previously confirmed peers. A single bounded multi-source Dijkstra search over the full graph uses historical confirmed accounts as sources; it returns nearest confirmed evidence, distance and the observed path. This avoids repeated searches per candidate. Shared attribute values themselves are not exposed by the API.

### Preventing label and future-data leakage

The original version computed graph features from the ground-truth fraud label before its train/test split. Excluding a node from its own fraud count did not prevent other unrevealed outcome labels from leaking into its graph features.

This version uses three distinct data inputs and a separate outcome file:

- `accounts.csv`: timestamped observations, not fraud labels;
- `transactions.csv`: events with timestamps and amounts;
- `confirmations.csv`: prior **independent** confirmations, each with a confirmation timestamp;
- `labels.csv`: synthetic outcomes, joined only after feature generation for supervised training/evaluation.

The feature builder filters account observations and events at the snapshot cutoff; candidate accounts cannot become seed sources. It computes 30-day transaction aggregates and 24-hour counts, with valid account-age and time-window handling. Account cohorts are disjoint across chronological snapshots. Historical seed accounts are excluded from the labeled candidate population.

For the fixed reference experiment there are five monthly snapshots: January–March train, April validation, May test (2,400 / 800 / 800 candidate accounts). The threshold for each variant is chosen on validation data using configured hypothetical false-positive (₹450) and false-negative (₹3,200) costs, not held-out outcomes. All four variants are then compared once on the same final snapshot. This is a synthetic temporal holdout, not an external real-world validation dataset.

## Results

See [reference evaluation](docs/evaluation.json) and [reference benchmark](docs/benchmark.json) for exact metrics and experiment metadata. These are from the locally executed default-seed experiment, not real customer data.

| Model inputs | Average precision | Precision | Recall | F1 | Estimated error cost (₹) |
|---|---:|---:|---:|---:|---:|
| Transactions only | 0.475 | 0.337 | 0.667 | 0.448 | 159,100 |
| Graph only | 0.721 | 0.590 | 0.823 | **0.687** | 79,150 |
| Transactions + strong graph | 0.716 | 0.456 | 0.760 | 0.570 | 112,750 |
| Transactions + full graph | **0.840** | 0.470 | **0.906** | 0.619 | **72,900** |

The declared combined investigation model improves average precision by approximately 0.365 over transaction-only, and achieves higher recall and lower hypothetical error cost for this particular simulated population. The graph-only model has better F1/precision at its own validation-selected threshold, highlighting the operational cost trade-off. Estimated costs are illustrative and do not represent money saved in production.

### Scaling benchmark

For a synthetic bucket in which 10,000 accounts share one attribute:

- Compact incidence graph: **10,000 edges**, actually constructed.
- Pairwise clique representation: **49,995,000 edges**, calculated analytically and deliberately not materialized.

Run `python -m scripts.benchmark` after training. The script measures graph construction/search at 1K, 5K and 10K accounts (three repeats) and 200 score previews + 100 explicit audited POSTs using Flask's in-process test client. Results depend on hardware and exclude network overhead. Snapshot probabilities are precomputed at service startup; the preview latency is not an uncached ML inference benchmark.

## REST API

| Endpoint | Description |
|---|---|
| `GET /api/health` | Model readiness/version and snapshot |
| `GET /api/summary` | Candidate counts and review threshold |
| `GET /api/accounts?limit=25&offset=0&status=all&q=acc_` | Paginated ranked candidate list |
| `GET /api/score/{account_id}` | Read-only current-snapshot score and observed evidence |
| `POST /api/score` | Record a decision with JSON body `{"account_id":"acc_0000000"}` (use a real ID from the accounts endpoint) |
| `GET /api/network/{account_id}` | Bounded observed network and path |
| `GET /api/metrics` | Actual train/validation/test comparison |
| `GET /api/audit?limit=20` | Persistent recent audit events; optional account filter |

Invalid limits, IDs, formats and missing accounts return validated 4xx JSON responses. The service verifies artifact version and input integrity before serving. Preview requests do not mutate audit history; explicit POST scoring records a UUID, timestamp, score, threshold, model version, feature values and explanation in SQLite.

## Test coverage

```bash
python -m pytest tests -q
```

The tests include graph connectivity and distance, no-seed cases, high-degree buckets, missing attributes, temporal transaction/confirmation filtering, target-label invariance, deterministic generation, label-free feature and serving paths, disjoint splits, cost thresholding, API input handling, pagination, audit persistence and payload limits.

GitHub Actions configuration is included to run the tests, regenerate the default dataset, train, evaluate and smoke-test the API on every push/pull request.

## Docker (optional)

The Dockerfile uses Python 3.12, regenerates the synthetic artifacts during build, and runs Gunicorn as a non-root user. The container serves synthetic demonstration data only.

```bash
docker build -t abuse-ring-sentinel .
docker run --rm -p 127.0.0.1:8000:8000 abuse-ring-sentinel
```

Open http://127.0.0.1:8000. The development environment did not expose a Docker daemon, so the Dockerfile is provided but its image build has not been executed here.

## Repository layout

| Directory/file | Purpose |
|---|---|
| `data/generate_synthetic_data.py` | Reproducible timestamped synthetic cohorts |
| `graph/` | Bipartite construction, components and heap-based Dijkstra |
| `features/` | Point-in-time transaction and graph features |
| `model/` | Model variants, validation threshold, evaluation |
| `api/` | Snapshot scoring/REST API |
| `demo/` | Responsive HTML/CSS/JavaScript dashboard |
| `audit/` | Persistent SQLite audit store |
| `explain/` | Deterministic factual indicator summaries |
| `scripts/benchmark.py` | Local scaling and API test-client benchmark |
| `docs/` | Versioned reference measurements and dashboard screenshots |
| `tests/` | Automated regression and integration tests |

## Limitations and next steps

- Synthetic cohorts deliberately encode signals and are independent by snapshot. Findings do not establish performance on evolving real-world fraud rings.
- The service is a local snapshot-based demonstration with bounded simulated transaction replay. Real payment streams and account/graph changes are not ingested.
- The new calibration pipeline compares an optional sigmoid mapping and the raw forest on a disjoint validation subset. A mapping is selected only when it improves Brier score with a positive slope; the untouched synthetic test reports Brier, log loss, 10-bin ECE and cost-aware serving metrics. Previously committed reference tables describe the original raw variant experiment, not the updated serving threshold. External validation remains necessary.
- Deterministic indicators reflect observed features, not causal explanations or proof of guilt. The prior optional LLM wording call was removed so that no key, external service or additional attribution claim is needed.
- The app is not intended to expose real personal or financial data publicly. Add access control, rate limits, stronger privacy controls, secured transport and appropriate evaluation before using a real dataset.

## Transaction replay and monitoring

After regenerating artifacts, open **Stream lab** or call `GET /api/stream?scenario=steady` / `?scenario=surge`. Both deterministic scenarios replay six 30-minute intervals. At each step, the app appends generated events, recomputes point-in-time features (including lookback windows), applies the trained serving model, records review counts, and calculates PSI for transaction count, 24-hour activity, mean amount and risk score against the original snapshot. A PSI ≥0.25 is an illustrative drift alert, not evidence of model degradation or guilt. Playback never mutates the source observations or audit store; it does not ingest real transaction data. The replay is capped at 360 synthetic events; only bounded example events and largest score changes are returned.

The original raw model comparison remains distinct from calibration and serving metrics. Calibration uses a stratified split of the existing validation snapshot only, separate fit and selection subsets, with threshold optimization on the selection subset. Identity is used if calibration is not supported by validation. Re-run the pipeline to generate actual measured results; do not cite the historical evaluation as calibrated model performance.

### Public demo export

After the standard training commands, run `python -m scripts.export_public_demo`. It exports a self-contained `public-demo/index.html` that can run without Python or credentials and be served on a static host. It includes a bounded 45-account sample (or fewer), observed graph evidence, actual calibrated synthetic model scores, two precomputed transaction replay scenarios, and browser-local review records. The summary represents the full test snapshot; the queue represents the smaller public sample. It is **not a live Flask server**. GitHub Actions builds the public demo as a downloadable artifact. Do not place real payment or personal data in the export.
