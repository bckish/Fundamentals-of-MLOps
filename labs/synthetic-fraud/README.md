# Synthetic Fraud-Scoring Model Lifecycle

An independent local MLOps portfolio exercise. It trains a small logistic classifier on 800 deterministic synthetic records and serves a versioned learning-only score. It never handles actual payments, customer data or financial decisions.

```mermaid
flowchart LR
  D[Seeded synthetic data] --> T[Train classifier]
  T --> E[Held-out evaluation]
  E --> A[Versioned JSON model artifact]
  A --> S[Inference HTTP service]
  S --> M[Prometheus-format telemetry]
```

The artifact stores model version, feature names, seed, dataset hash and metrics. It is JSON rather than executable serialization. The model exposes only normalized synthetic features in [0,1].

## Run locally

```bash
python3 -W error -m unittest -v
python3 model.py
python3 serve.py
```

In another terminal:

```bash
curl http://127.0.0.1:8080/healthz
curl -H 'Content-Type: application/json' -d '{"features":[0.9,0.9,0.9]}' http://127.0.0.1:8080/predict
curl http://127.0.0.1:8080/metrics
```

Or `docker build -t synthetic-fraud:local .` and `docker run --rm -p 127.0.0.1:8080:8080 synthetic-fraud:local`.

## Local Kubernetes

```bash
kind create cluster --name fraud-lab --image kindest/node:v1.34.3 --kubeconfig ./fraud-lab.kubeconfig
kind load docker-image --name fraud-lab synthetic-fraud:local
kubectl --kubeconfig ./fraud-lab.kubeconfig create namespace ml-lab
kubectl --kubeconfig ./fraud-lab.kubeconfig -n ml-lab apply -f k8s.yaml
kubectl --kubeconfig ./fraud-lab.kubeconfig -n ml-lab rollout status deployment/synthetic-fraud
kubectl --kubeconfig ./fraud-lab.kubeconfig -n ml-lab port-forward service/synthetic-fraud 18086:8080
```

Use the same endpoints at port 18086. If ARM64 image loading fails, export with `docker image save --platform linux/arm64 -o fraud-api.tar synthetic-fraud:local` and use `kind load image-archive --name fraud-lab fraud-api.tar`. Clean up with `kind delete cluster --name fraud-lab --kubeconfig ./fraud-lab.kubeconfig`.

## Local artifact tracking

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-tracking.txt
bash verify-tracking.sh
```

The verification uses a temporary DVC project and a local filesystem remote, plus an SQLite-backed MLflow tracking store. It checks an unchanged repeat pipeline, restores an artifact after removing the local cache, and downloads the logged MLflow artifact for byte comparison. It uses only the synthetic dataset.

## Evidence and limitations

26 November 2026: three strict tests passed, including deterministic training, invalid-input rejection, HTTP and telemetry; local Docker inference and metrics passed. The Kind v1.34.3 deployment reached Ready and returned a synthetic score and Prometheus-format counters through the ClusterIP service. On the 160 held-out synthetic rows: accuracy 95.625%, precision 93.056%, recall 97.101%. These figures are only for an intentionally generated educational dataset, not evidence of real fraud detection.

29 November 2026: DVC reproduction and local push/pull passed with an identical artifact digest. MLflow recorded the seed, model version, dataset hash and held-out metrics and returned an identical downloaded JSON artifact. Production data governance and GitOps remain separate future milestones.

## Local model registry promotion and rollback

After installing `requirements-tracking.txt` in the virtual environment above, run:

```bash
python verify_registry.py
```

The exercise stores three versioned JSON model artifacts and SHA-256 digests in a temporary SQLite-backed MLflow registry. A deterministic educational gate checks held-out accuracy of at least 90% and recall of at least 85% before assigning the `champion` alias. It rejects an actual untrained control model, promotes a second seeded model, resolves its verified artifact, and starts a loopback inference service to test the selected version. Rollback restores the first alias and original HTTP response. No executable serialization or real customer data is used.

Verified 29 November 2026: all registry, quality-gate, checksum, promotion, inference and rollback checks passed. These thresholds and metrics are illustrative for synthetic data, not production risk decisions. Live lifecycle monitoring and production governance remain open. See [MLflow Model Registry](https://www.mlflow.org/docs/latest/registry/).

## KServe standard-mode deployment and drift baseline

Create a disposable cluster, install cert-manager and KServe using the pinned official charts, then run the local predictor smoke test:

```bash
kind create cluster --name ml-kserve-lab --image kindest/node:v1.34.3 --kubeconfig ./ml-kserve.kubeconfig
kubectl --kubeconfig ./ml-kserve.kubeconfig apply -f https://github.com/cert-manager/cert-manager/releases/download/v1.21.2/cert-manager.yaml
kubectl --kubeconfig ./ml-kserve.kubeconfig -n cert-manager rollout status deployment/cert-manager-webhook
helm --kubeconfig ./ml-kserve.kubeconfig install kserve-crd oci://ghcr.io/kserve/charts/kserve-crd --version v0.21.0 --namespace kserve --create-namespace
helm --kubeconfig ./ml-kserve.kubeconfig install kserve-resources oci://ghcr.io/kserve/charts/kserve-resources --version v0.21.0 --namespace kserve --set kserve.controller.deploymentMode=Standard --wait
bash verify-kserve.sh ./ml-kserve.kubeconfig
kind delete cluster --name ml-kserve-lab --kubeconfig ./ml-kserve.kubeconfig
python drift.py
```

The script loads a locally built non-root predictor image into Kind and creates an internal InferenceService. The existing `/predict` endpoint remains compatible with the checkout, and the predictor also supports a bounded V1 batch of up to 32 normalized synthetic inputs. A separate drift script compares fixed-bin Population Stability Index values with an illustrative 0.25 threshold; reports are advisory, not automatic retraining.

Verified 29 November 2026: all six model/drift tests passed, KServe v0.21.0 reconciled the actual InferenceService to Ready and two valid predictions returned through the predictor ClusterIP. Identical feature distributions produced no drift, and a deterministic shifted amount feature was the only flagged feature. No external endpoint, cloud deployment, live drift telemetry or production model lifecycle claim. See [KServe installation](https://kserve.github.io/website/docs/install/kserve-install).

### KServe candidate rollout and rollback

The same `verify-kserve.sh` now builds distinct local images for deterministic seeds 42 and 43, loads both into Kind, patches the InferenceService predictor image and verifies actual HTTP responses for the candidate and rollback. The original seed-42 `model.json` remains reproducible; `MODEL_SEED=43` creates a version-tagged candidate. Verified 29 November 2026: both images passed all six tests, the actual KServe resource reached Ready, the candidate returned a distinct score and model identity, and rolling back restored the original complete prediction response. This tests a single-replica internal image change, not traffic splitting, uninterrupted availability, registry-linked release approval or production fraud decisions.

### Live, advisory model-drift metrics

```bash
python3 -W error -m unittest -v
bash telemetry/verify.sh
```

The serving handler accumulates ten fixed histogram buckets per feature for each non-overlapping window of 200 accepted rows. It excludes entire invalid batches, stores no raw input, and publishes the completed window PSI, window counter, readiness and pending-row count under fixed metric names. The reference distribution is the first 200 deterministic synthetic samples of the model seed. The optional Compose lab uses a real Prometheus scrape and an advisory rule at PSI 0.25; metrics remain internal and no retraining or deployment is triggered.

Verified 30 November 2026: seven model/drift tests passed. The actual inference API accepted 24 valid batch requests (600 rows) and rejected one invalid batch. Prometheus observed three complete windows: no drift, only `normalized_amount` flagged, and no drift again with the alert resolved. Velocity and distance remained zero, and the pending-row count returned to zero. Metrics are process-local and reset on restart; production windows, representative reference distributions, calibration, distributed aggregation and real model quality monitoring remain open.

## Two-replica MLflow tracking continuity

```bash
bash ha/verify.sh
```

Two MLflow 3.18.0 tracking servers share PostgreSQL 16 metadata and a named artifact volume inside an internal Compose network. Database migrations run before servers start; the script generates a disposable database password and exposes no ports. The probe writes a synthetic run and text artifact, verifies the exact SHA-256 through both HTTP APIs, stops replica A, checks and updates the run through B, then restarts A and verifies the new metric. All lab volumes and containers are removed at exit.

Verified 30 November 2026: all three continuity probes passed. This demonstrates application-replica continuity, not automatic load-balancer failover, production database/storage high availability, remote object storage, authentication or TLS. See [MLflow tracking server architecture](https://mlflow.org/docs/latest/tracking/server/).

## Local CI/CD with actual Argo CD

```bash
kind create cluster --name ml-gitops-lab --image kindest/node:v1.34.3 --kubeconfig ./ml-gitops.kubeconfig
helm --kubeconfig ./ml-gitops.kubeconfig upgrade --install argocd argo-cd --repo https://argoproj.github.io/argo-helm --version 10.20.0 --namespace argocd --create-namespace --wait --timeout 5m
bash gitops/verify.sh ./ml-gitops.kubeconfig
kind delete cluster --name ml-gitops-lab --kubeconfig ./ml-gitops.kubeconfig
```

The local CI job builds two images only after their embedded tests pass, creates a temporary Git repository, and imports the images into Kind. Actual Argo CD Applications reconcile candidate and release separately under Restricted Pod Security. The release moves only after the candidate is Healthy/Synced to its exact Git revision and returns a valid, distinct synthetic prediction. A forward Git revert restores the original response. The Git fixture serves read-only HTTP inside the cluster; the lab runner updates only its synthetic refs. No external registry, production Git credentials, production release approval or external endpoints are involved.

Verified 30 November 2026: the candidate and release reached their expected exact revisions, candidate promotion served the same prediction as the candidate, and Git revert restored the first complete HTTP response. The disposable cluster was deleted.
