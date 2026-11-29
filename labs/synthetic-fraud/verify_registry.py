"""Local MLflow registry promotion and rollback with synthetic JSON models only."""
import hashlib
import json
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from model import dataset, score, train
from serve import make_handler

NAME = "synthetic-fraud"
FEATURES = [0.8, 0.7, 0.6]


def register(client, experiment, root, model, label):
    artifact = root / f"{label}.json"
    artifact.write_text(json.dumps(model, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    with mlflow.start_run(experiment_id=experiment) as run:
        mlflow.log_metrics(model["metrics"])
        mlflow.log_param("dataset_sha256", model["dataset_sha256"])
        mlflow.log_artifact(str(artifact))
    version = client.create_model_version(NAME, client.get_run(run.info.run_id).info.artifact_uri, run_id=run.info.run_id,
                                          tags={"artifact_sha256": digest, "artifact_name": artifact.name})
    return version.version


def resolve(client, alias, root):
    version = client.get_model_version_by_alias(NAME, alias)
    artifact = Path(client.download_artifacts(version.run_id, version.tags["artifact_name"], str(root)))
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != version.tags["artifact_sha256"]:
        raise ValueError("model artifact checksum mismatch")
    return version.version, json.loads(artifact.read_text())


def promote(client, version):
    record = client.get_model_version(NAME, version)
    metrics = client.get_run(record.run_id).data.metrics
    if metrics.get("accuracy", 0) < .90 or metrics.get("recall", 0) < .85:
        return False
    client.set_registered_model_alias(NAME, "champion", version)
    return True


def request(model):
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/predict", data=json.dumps({"features": FEATURES}).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3) as response:
                body = json.load(response)
            assert body["model"] == model["model_version"] and body["score"] == round(score(model, FEATURES), 6)
            return body
        finally:
            server.shutdown()
            thread.join()


def main():
    with tempfile.TemporaryDirectory(prefix="mlflow-registry-") as directory:
        root = Path(directory)
        mlflow.set_tracking_uri("sqlite:///" + str(root / "tracking.db"))
        client = MlflowClient()
        experiment = client.create_experiment("local-gates", artifact_location=(root / "artifacts").as_uri())
        client.create_registered_model(NAME)
        baseline, challenger = train(42), train(43)
        baseline["model_version"], challenger["model_version"] = "seed-42", "seed-43"
        degraded = {**baseline, "weights": [0., 0., 0.], "bias": -1., "model_version": "untrained-control"}
        rows = dataset(42)[640:]
        degraded["metrics"] = {"accuracy": sum(y == 0 for _, y in rows) / len(rows), "recall": 0.0}
        first = register(client, experiment, root, baseline, "baseline")
        second = register(client, experiment, root, challenger, "challenger")
        bad = register(client, experiment, root, degraded, "degraded")
        assert promote(client, first)
        assert resolve(client, "champion", root)[0] == first
        first_response = request(resolve(client, "champion", root)[1])
        assert not promote(client, bad)
        assert resolve(client, "champion", root)[0] == first
        assert promote(client, second)
        assert resolve(client, "champion", root)[0] == second
        second_response = request(resolve(client, "champion", root)[1])
        assert second_response["model"] != first_response["model"]
        assert promote(client, first)
        assert request(resolve(client, "champion", root)[1]) == first_response
        print("PASS: registry quality gate rejected untrained version; champion promotion and rollback restored original HTTP response")


if __name__ == "__main__":
    main()
