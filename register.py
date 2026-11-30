"""Publish each distinct trained bundle once under a stable registry alias."""
import hashlib
import json

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from model import Bundle, Features, ROOT, VERSIONS


class ChurnModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from pathlib import Path
        self.bundle = Bundle(Path(context.artifacts["bundle"]))

    def predict(self, context, model_input):
        return [self.bundle.predict(Features.model_validate(row))[0] for row in model_input.to_dict("records")]


def main():
    mlflow.set_experiment("churn-training")
    client = MlflowClient()
    for version in VERSIONS:
        alias = f"release-{version}"
        folder = ROOT / version
        meta = json.loads((folder / "bundle.json").read_text())
        digest = hashlib.sha256((folder / "weights.pt").read_bytes() + (folder / "bundle.json").read_bytes()).hexdigest()
        try:
            current = client.get_model_version_by_alias("ModelServe", alias)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
        else:
            if current.tags.get("bundle_sha256") == digest:
                continue
        with mlflow.start_run(run_name=version) as run:
            mlflow.log_params(meta["params"])
            mlflow.log_metrics(meta["metrics"])
            mlflow.pyfunc.log_model("model", python_model=ChurnModel(), artifacts={"bundle": str(folder)},
                                    code_paths=["model.py", "register.py"], pip_requirements="requirements.txt")
            entry = mlflow.register_model(f"runs:/{run.info.run_id}/model", "ModelServe")
            client.set_model_version_tag("ModelServe", entry.version, "bundle_sha256", digest)
            client.set_registered_model_alias("ModelServe", alias, entry.version)


if __name__ == "__main__":
    main()
