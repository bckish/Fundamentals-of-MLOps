"""Exercise two real MLflow servers with only synthetic metadata and artifacts."""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import mlflow
from mlflow import MlflowClient

BLOB = b"synthetic model artifact for replica continuity\n"
EVIDENCE = Path("/evidence/run.json")


def client(name):
    uri = f"http://tracking-{name}:5000"
    for _ in range(100):
        try:
            with urlopen(f"{uri}/health", timeout=2) as response:
                if response.status == 200:
                    mlflow.set_tracking_uri(uri)
                    return MlflowClient(tracking_uri=uri)
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"tracking replica {name} not ready")


def verify(api, run_id):
    run = api.get_run(run_id)
    assert run.data.params["dataset"] == "synthetic"
    assert run.data.metrics["quality"] == 0.95
    assert run.info.status == "FINISHED"
    with tempfile.TemporaryDirectory() as temp:
        result = Path(api.download_artifacts(run_id, "model.txt", temp))
        assert hashlib.sha256(result.read_bytes()).digest() == hashlib.sha256(BLOB).digest()


if sys.argv[1] == "write":
    api = client("a")
    experiment = api.create_experiment("replica-continuity")
    run_id = api.create_run(experiment).info.run_id
    api.log_param(run_id, "dataset", "synthetic")
    api.log_metric(run_id, "quality", 0.95)
    with tempfile.TemporaryDirectory() as temp:
        artifact = Path(temp) / "model.txt"
        artifact.write_bytes(BLOB)
        api.log_artifact(run_id, str(artifact))
    api.set_terminated(run_id)
    verify(api, run_id)
    verify(client("b"), run_id)
    EVIDENCE.write_text(json.dumps({"run_id": run_id}))
    print("PASS: identical run metadata and artifact hash from both tracking replicas")
elif sys.argv[1] == "failover":
    run_id = json.loads(EVIDENCE.read_text())["run_id"]
    api = client("b")
    verify(api, run_id)
    api.log_metric(run_id, "continuity", 1.0)
    assert api.get_run(run_id).data.metrics["continuity"] == 1.0
    print("PASS: surviving replica preserves metadata and artifacts and accepts a new metric")
elif sys.argv[1] == "rejoin":
    run_id = json.loads(EVIDENCE.read_text())["run_id"]
    api = client("a")
    verify(api, run_id)
    assert api.get_run(run_id).data.metrics["continuity"] == 1.0
    print("PASS: restarted replica observes the surviving replica's write")
else:
    raise SystemExit("expected write, failover or rejoin")
