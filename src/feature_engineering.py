
import re
import pandas as pd


def create_features(data):
    features = pd.DataFrame(index=data.index)

    content = data["content"].fillna("").astype(str)

    features["level"] = data["level"]
    features["component"] = data["component"]
    features["message_length"] = content.str.len()

    features["http_status"] = pd.to_numeric(
        content.str.extract(r"status:\s*(\d{3})")[0],
        errors="coerce"
    )

    features["response_time"] = pd.to_numeric(
        content.str.extract(r"time:\s*([\d.]+)")[0],
        errors="coerce"
    )

    features["response_length"] = pd.to_numeric(
        content.str.extract(r"len:\s*(\d+)")[0],
        errors="coerce"
    )

    features["http_method"] = content.str.extract(
        r'"(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s'
    )[0]

    features["creating_image"] = content.str.contains(
        "creating image", case=False
    ).astype(int)

    features["vm_stopped"] = content.str.contains(
        "vm stopped", case=False
    ).astype(int)

    features["vm_started"] = content.str.contains(
        "vm started", case=False
    ).astype(int)

    features["http_status_category"] = (
        features["http_status"]
        .astype("Int64")
        .astype("string")
        .fillna("NON_HTTP")
    )

    features["has_http_request"] = (
        features["http_method"].notna()
    ).astype(int)

    features = features.drop(columns=["http_status"])

    return features
