import sys
import unittest
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from feature_engineering import create_features


class TestOpenStackPipeline(unittest.TestCase):

    def setUp(self):
        self.sample = pd.DataFrame({
            "content": [
                '"GET /v2/images HTTP/1.1" status: 200 time: 0.25 len: 512',
                "VM stopped successfully",
                "VM started successfully",
                None
            ],
            "level": ["INFO", "WARNING", "INFO", "ERROR"],
            "component": [
                "nova.api",
                "nova.compute",
                "nova.compute",
                "nova.compute"
            ]
        })

    def test_feature_extraction(self):
        features = create_features(self.sample)

        self.assertEqual(len(features), 4)
        self.assertEqual(len(features.columns), 11)

    def test_http_feature_extraction(self):
        features = create_features(self.sample)

        self.assertEqual(features.iloc[0]["http_method"], "GET")
        self.assertEqual(features.iloc[0]["http_status_category"], "200")
        self.assertEqual(features.iloc[0]["has_http_request"], 1)

    def test_vm_activity_indicators(self):
        features = create_features(self.sample)

        self.assertEqual(features.iloc[1]["vm_stopped"], 1)
        self.assertEqual(features.iloc[2]["vm_started"], 1)
        self.assertEqual(features.iloc[0]["vm_stopped"], 0)

    def test_missing_content_handling(self):
        features = create_features(self.sample)

        self.assertEqual(features.iloc[3]["message_length"], 0)
        self.assertEqual(
            features.iloc[3]["http_status_category"],
            "NON_HTTP"
        )
        self.assertEqual(features.iloc[3]["has_http_request"], 0)


if __name__ == "__main__":
    unittest.main()
