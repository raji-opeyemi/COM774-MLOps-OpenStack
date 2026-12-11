
import os
import joblib
import pandas as pd

from feature_engineering import create_features

artifacts = None


def init():
    global artifacts

    model_dir = os.environ.get("AZUREML_MODEL_DIR")

    if not model_dir:
        raise EnvironmentError(
            "AZUREML_MODEL_DIR environment variable is not set."
        )

    # Search recursively because Azure may mount the model
    # directly or inside a nested model_output directory.
    model_path = None

    for root, _, files in os.walk(model_dir):
        if "openstack_anomaly_model.joblib" in files:
            model_path = os.path.join(
                root,
                "openstack_anomaly_model.joblib"
            )
            break

    if model_path is None:
        raise FileNotFoundError(
            "openstack_anomaly_model.joblib was not found "
            f"inside AZUREML_MODEL_DIR: {model_dir}"
        )

    artifacts = joblib.load(model_path)

    if not isinstance(artifacts, dict):
        raise ValueError(
            "The loaded model artifact is not a dictionary."
        )

    required_keys = [
        "feature_columns",
        "preprocessor",
        "model",
        "threshold"
    ]

    missing_keys = [
        key for key in required_keys
        if key not in artifacts
    ]

    if missing_keys:
        raise ValueError(
            f"Model artifact is missing keys: {missing_keys}"
        )


def run(mini_batch):
    if artifacts is None:
        raise RuntimeError(
            "Model is not loaded. Azure must call init() first."
        )

    results = []

    for file_path in mini_batch:

        # Process CSV files only.
        if not str(file_path).lower().endswith(".csv"):
            continue

        df = pd.read_csv(file_path)

        if df.empty:
            continue

        features = create_features(df)

        if "http_method" in features.columns:
            features["http_method"] = (
                features["http_method"].fillna("NON_HTTP")
            )

        X = features[artifacts["feature_columns"]]

        X_processed = artifacts["preprocessor"].transform(X)

        scores = artifacts["model"].decision_function(
            X_processed
        )

        threshold = artifacts["threshold"]

        predictions = (scores < threshold).astype(int)

        for index, (score, prediction) in enumerate(
            zip(scores, predictions)
        ):
            results.append({
                "record_index": index,
                "anomaly_score": float(score),
                "is_anomaly": int(prediction)
            })

    return pd.DataFrame(
        results,
        columns=[
            "record_index",
            "anomaly_score",
            "is_anomaly"
        ]
    )
