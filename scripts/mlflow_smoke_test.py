"""Smoke test for the MLflow remote tracking server.

Creates (or reuses) a dedicated experiment and logs a dummy `test_run` with
params, metrics, a tag and a small artifact, then reads it back.

Usage:
    uv run python scripts/mlflow_smoke_test.py [--experiment NAME]
"""
import argparse
import os
import tempfile
from pathlib import Path

import mlflow
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="mlflow_migration_smoke_test")
    args = parser.parse_args()

    load_dotenv(REPO / ".env")
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")

    experiment = mlflow.set_experiment(args.experiment)
    print(f"Experiment: {experiment.name} (id={experiment.experiment_id})")
    print(f"Artifact location: {experiment.artifact_location}")

    with mlflow.start_run(run_name="test_run") as run:
        mlflow.set_tag("purpose", "tracking-uri-migration-check")
        mlflow.log_params({"alpha": 0.1, "model": "dummy"})
        for step in range(5):
            mlflow.log_metric("loss", 1.0 / (step + 1), step=step)

        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "hello.txt"
            fp.write_text("mlflow smoke test artifact\n")
            mlflow.log_artifact(str(fp), artifact_path="smoke")

        run_id = run.info.run_id

    # Read back to confirm the server persisted everything.
    client = mlflow.MlflowClient()
    fetched = client.get_run(run_id)
    artifacts = [a.path for a in client.list_artifacts(run_id, "smoke")]
    print(f"Run id: {run_id}  status={fetched.info.status}")
    print(f"Params: {fetched.data.params}")
    print(f"Metrics: {fetched.data.metrics}")
    print(f"Artifacts: {artifacts}")
    assert fetched.data.params["model"] == "dummy"
    assert "smoke/hello.txt" in artifacts
    print("OK: MLflow remote tracking works.")


if __name__ == "__main__":
    main()
