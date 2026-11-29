"""Record a synthetic training run using a local SQLite MLflow backend."""
import argparse
import json
from pathlib import Path
import mlflow
from mlflow import MlflowClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args()
    root = args.workdir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    model = json.loads(args.artifact.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri("sqlite:///" + str(root / "tracking.db"))
    client = MlflowClient()
    name = "synthetic-fraud-lab"
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name, artifact_location=(root / "artifacts").as_uri())
    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_params({"seed": model["seed"], "model_version": model["model_version"], "dataset_sha256": model["dataset_sha256"]})
        mlflow.log_metrics(model["metrics"])
        mlflow.log_artifact(str(args.artifact))
        run_id = run.info.run_id
    saved = client.get_run(run_id)
    assert saved.data.params["dataset_sha256"] == model["dataset_sha256"]
    assert saved.data.metrics["accuracy"] == model["metrics"]["accuracy"]
    target = root / "retrieved"
    target.mkdir(exist_ok=True)
    downloaded = client.download_artifacts(run_id, args.artifact.name, str(target))
    assert Path(downloaded).read_bytes() == args.artifact.read_bytes()
    print(f"PASS: local MLflow run {run_id} metrics, parameters and artifact match")


if __name__ == "__main__":
    main()
