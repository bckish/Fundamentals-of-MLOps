# MLOps Foundations — Synthetic Model Lifecycle

An independent local-first engineering lab for reproducible model training, artifact lineage, inference deployment and operational monitoring. All model inputs are deterministic synthetic records; no real customer data or financial decisions are involved.

## Featured portfolio lab

[**Synthetic fraud-scoring lifecycle: architecture, setup and test evidence**](labs/synthetic-fraud/README.md)

| Lifecycle step | Demonstrated local evidence |
| --- | --- |
| Train and evaluate | Deterministic logistic classifier, seeded dataset and held-out synthetic evaluation. |
| Track and version | DVC artifact restoration, MLflow registry, quality gate and verified model checksum. |
| Serve and release | Docker and actual KServe inference, candidate rollout/rollback, local Argo CD promotion and Git revert. |
| Observe | Real Prometheus queries over synthetic feature drift, alert resolution and bounded model inputs. |
| Recover | Two MLflow tracking replicas with shared lab storage; verified run/artifact continuity after a replica restart. |

## Quick local check

```bash
cd labs/synthetic-fraud
python3 -W error -m unittest -v
python3 model.py
```

The [lab README](labs/synthetic-fraud/README.md) includes the complete instructions, dated results and limitations for Docker, DVC, MLflow, KServe and GitOps. These experiments do not establish real fraud-detection performance, production model governance or managed-cloud availability.

## Existing course material

The existing MLOps foundation course examples in `01-data-transformation` through `06-orchestration` are retained unchanged. The separate `labs/synthetic-fraud` directory contains the independent portfolio implementation. See the [complete project portfolio](https://github.com/bckish/devops-cloud-portfolio).
