import mlflow
import mlflow.sklearn

from config.config import MLFLOW_TRACKING_URI, MLFLOW_EXP_PIPELINE, ARTIFACT_PIPELINE
from src.utils.io import save_artifact


# =========================
# SETUP MLFLOW
# =========================
def _setup_mlflow(experiment_name: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)


# =========================
# TRAIN PIPELINE
# =========================
def train_pipeline(pipeline, X_train, y_train):
    _setup_mlflow(MLFLOW_EXP_PIPELINE)

    with mlflow.start_run() as run:
        # train
        pipeline.fit(X_train, y_train)

        # log model
        mlflow.sklearn.log_model(pipeline, "model")

        # save artifact (pkl)
        save_artifact(pipeline, ARTIFACT_PIPELINE)

        print(f"Pipeline trained. Run ID: {run.info.run_id}")

        return run.info.run_id