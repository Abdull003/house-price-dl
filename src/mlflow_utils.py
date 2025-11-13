# src/mlflow_utils.py
import mlflow
import os
import json

def init_mlflow(experiment_name="hybrid_house_price"):
    mlflow.set_experiment(experiment_name)

def log_run_artifacts(run_name, model, metadata_paths, params, metrics, out_dir="mlruns"):
    """
    Log params, metrics and artifacts to mlflow.
    - model: keras model object (mlflow.keras.log_model used)
    - metadata_paths: list of file paths to log as artifacts
    """
    with mlflow.start_run(run_name=run_name):
        for k,v in params.items():
            mlflow.log_param(k, v)
        for k,v in metrics.items():
            mlflow.log_metric(k, v)
        # log model
        mlflow.keras.log_model(model, "keras_model")
        # artifacts
        for p in metadata_paths:
            if os.path.exists(p):
                mlflow.log_artifact(p)
