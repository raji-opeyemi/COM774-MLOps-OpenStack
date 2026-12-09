
import os
import json
import argparse
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import IsolationForest

from feature_engineering import create_features


def train_model(data_dir, artifact_dir):

    os.makedirs(artifact_dir, exist_ok=True)

    # Load the processed datasets.
    normal1 = pd.read_csv(
        os.path.join(data_dir, "normal1_final.csv")
    )
    normal2 = pd.read_csv(
        os.path.join(data_dir, "normal2_final.csv")
    )
    abnormal = pd.read_csv(
        os.path.join(data_dir, "abnormal_final.csv")
    )

    for df in [normal1, normal2, abnormal]:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    normal1["dataset_group"] = "normal"
    normal2["dataset_group"] = "normal"
    abnormal["dataset_group"] = "abnormal"

    normal_pool = pd.concat(
        [normal1, normal2],
        ignore_index=True
    ).sort_values("timestamp")

    split_time = normal_pool["timestamp"].quantile(0.80)

    train_normal = normal_pool[
        normal_pool["timestamp"] <= split_time
    ].copy()

    validation_normal = normal_pool[
        normal_pool["timestamp"] > split_time
    ].copy()

    calibration_split_time = (
        train_normal["timestamp"].quantile(0.80)
    )

    model_fit_normal = train_normal[
        train_normal["timestamp"] <= calibration_split_time
    ].copy()

    calibration_normal = train_normal[
        train_normal["timestamp"] > calibration_split_time
    ].copy()

    combined = pd.concat(
        [normal1, normal2, abnormal],
        ignore_index=True
    )

    # Generate the model features.
    all_features = create_features(combined)

    X_fit = all_features.loc[model_fit_normal.index].copy()
    X_calibration = all_features.loc[calibration_normal.index].copy()
    X_validation = all_features.loc[validation_normal.index].copy()
    abnormal_indices = combined.index[
        combined["dataset_group"] == "abnormal"
    ]
    X_abnormal = all_features.loc[abnormal_indices].copy()

    for X in [X_fit, X_calibration, X_validation, X_abnormal]:
        X["http_method"] = X["http_method"].fillna("NON_HTTP")

    numerical_features = [
        "message_length",
        "response_time",
        "response_length"
    ]

    categorical_features = [
        "level",
        "component",
        "http_method",
        "http_status_category"
    ]

    binary_features = [
        "creating_image",
        "vm_stopped",
        "vm_started",
        "has_http_request"
    ]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
        ("binary", "passthrough", binary_features)
    ])

    # Fit preprocessing only on model-fitting data.
    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_calibration_processed = preprocessor.transform(X_calibration)
    X_validation_processed = preprocessor.transform(X_validation)
    X_abnormal_processed = preprocessor.transform(X_abnormal)

    # Train the Isolation Forest model.
    model = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_fit_processed)

    # Calibrate using normal calibration data.
    calibration_scores = model.decision_function(
        X_calibration_processed
    )

    threshold = float(
        pd.Series(calibration_scores).quantile(0.05)
    )

    # Evaluate the model.
    validation_scores = model.decision_function(
        X_validation_processed
    )

    abnormal_scores = model.decision_function(
        X_abnormal_processed
    )

    validation_flag_rate = float(
        (validation_scores < threshold).mean() * 100
    )

    abnormal_flag_rate = float(
        (abnormal_scores < threshold).mean() * 100
    )

    # Save the model artefacts.
    model_artifacts = {
        "model": model,
        "preprocessor": preprocessor,
        "threshold": threshold,
        "feature_columns": list(X_fit.columns),
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "binary_features": binary_features
    }

    joblib.dump(
        model_artifacts,
        os.path.join(
            artifact_dir,
            "openstack_anomaly_model.joblib"
        )
    )

    # Save evaluation metrics.
    evaluation = {
        "model_name": "IsolationForest",
        "training_records": len(model_fit_normal),
        "calibration_records": len(calibration_normal),
        "validation_records": len(validation_normal),
        "abnormal_challenge_records": len(abnormal),
        "processed_features": int(X_fit_processed.shape[1]),
        "threshold": threshold,
        "normal_validation_flag_rate_percent": validation_flag_rate,
        "abnormal_challenge_flag_rate_percent": abnormal_flag_rate
    }

    with open(
        os.path.join(artifact_dir, "model_evaluation.json"),
        "w"
    ) as file:
        json.dump(evaluation, file, indent=4)

    return evaluation

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--artifact_dir",
        type=str,
        required=True
    )

    args = parser.parse_args()

    evaluation = train_model(
        data_dir=args.data_dir,
        artifact_dir=args.artifact_dir
    )

    print(json.dumps(evaluation, indent=4))