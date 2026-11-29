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

29 November 2026: DVC reproduction and local push/pull passed with an identical artifact digest. MLflow recorded the seed, model version, dataset hash and held-out metrics and returned an identical downloaded JSON artifact. KServe, production data governance, drift monitoring and GitOps remain separate future milestones.

## Local model registry promotion and rollback

After installing `requirements-tracking.txt` in the virtual environment above, run:

```bash
python verify_registry.py
```

The exercise stores three versioned JSON model artifacts and SHA-256 digests in a temporary SQLite-backed MLflow registry. A deterministic educational gate checks held-out accuracy of at least 90% and recall of at least 85% before assigning the `champion` alias. It rejects an actual untrained control model, promotes a second seeded model, resolves its verified artifact, and starts a loopback inference service to test the selected version. Rollback restores the first alias and original HTTP response. No executable serialization or real customer data is used.

Verified 29 November 2026: all registry, quality-gate, checksum, promotion, inference and rollback checks passed. These thresholds and metrics are illustrative for synthetic data, not production risk decisions. KServe controller deployment, live lifecycle monitoring and production governance remain open. See [MLflow Model Registry](https://www.mlflow.org/docs/latest/registry/).
