
import sys
import unittest
import joblib
import pandas as pd

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from feature_engineering import create_features


class TestOpenStackPipeline(unittest.TestCase):

    def test_feature_extraction(self):
        sample = pd.DataFrame({
            "content": [
                "GET /v2/images HTTP/1.1",
                "VM stopped successfully"
            ],
            "level": ["INFO", "WARNING"],
            "component": ["nova.compute", "nova.compute"]
        })

        features = create_features(sample)

        self.assertEqual(len(features.columns), 11)
        self.assertEqual(len(features), 2)

    def test_model_artifact(self):
        model_path = (
            PROJECT_DIR /
            "CW2_MLOps_Artifacts" /
            "openstack_anomaly_model.joblib"
        )

        artifacts = joblib.load(model_path)

        self.assertIn("model", artifacts)
        self.assertIn("preprocessor", artifacts)
        self.assertIn("threshold", artifacts)

    def test_model_prediction(self):
        model_path = (
            PROJECT_DIR /
            "CW2_MLOps_Artifacts" /
            "openstack_anomaly_model.joblib"
        )

        artifacts = joblib.load(model_path)
        model = artifacts["model"]

        sample = pd.DataFrame(
            [[0] * 33],
            columns=range(33)
        )

        prediction = model.predict(sample)

        self.assertEqual(len(prediction), 1)
        self.assertIn(prediction[0], [-1, 1])


if __name__ == "__main__":
    unittest.main()
