import io
import tempfile
import unittest
from pathlib import Path

from app import create_app


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        root = Path(self.temp_directory.name)
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-secret",
                "UPLOAD_FOLDER": root / "datasets",
                "MODEL_PATH": root / "models" / "traffic_dnn.keras",
                "RESULTS_PATH": root / "models" / "results.json",
                "ANALYSIS_PATH": root / "models" / "analysis.csv",
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_navigation_pages_load(self):
        for route in (
            "/",
            "/upload",
            "/training",
            "/architecture",
            "/analysis",
            "/predict",
            "/threats",
            "/performance",
            "/about",
        ):
            response = self.client.get(route)
            self.assertEqual(response.status_code, 200, route)
            self.assertIn(b"Deep Learning Architecture", response.data)

    def test_exhibition_landing_page_and_pipeline_controls_load(self):
        response = self.client.get("/demonstration")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Explore the Project", response.data)
        self.assertIn(b"See How It Works", response.data)
        self.assertIn(b"Try the Actual Live Demo", response.data)
        self.assertIn(b"Network traffic data input", response.data)
        self.assertIn(b"Data preprocessing", response.data)
        self.assertIn(b"Feature preparation", response.data)
        self.assertIn(b"Deep Learning processing", response.data)
        self.assertIn(b"Classification", response.data)
        self.assertIn(b"Final result", response.data)
        self.assertIn(b"animation-start", response.data)
        self.assertIn(b"animation-pause", response.data)
        self.assertIn(b"animation-replay", response.data)

    def test_architecture_and_training_show_empty_states_before_training(self):
        arch_page = self.client.get("/architecture")
        self.assertEqual(arch_page.status_code, 200)
        self.assertIn(b"No trained Keras model available", arch_page.data)

        training_page = self.client.get("/training")
        self.assertEqual(training_page.status_code, 200)
        self.assertIn(b"No training history available", training_page.data)

    def test_upload_then_train_and_view_results(self):
        csv_data = (
            "duration,protocol,label\n"
            "1,tcp,BENIGN\n2,udp,Attack\n3,tcp,BENIGN\n4,udp,Attack\n"
            "5,tcp,BENIGN\n6,udp,Attack\n7,tcp,BENIGN\n8,udp,Attack\n"
            "9,tcp,BENIGN\n10,udp,Attack\n11,tcp,BENIGN\n12,udp,Attack\n"
        )
        response = self.client.post(
            "/upload",
            data={"dataset": (io.BytesIO(csv_data.encode()), "traffic.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Target / label column", response.data)
        response = self.client.post(
            "/train",
            data={"target_column": "label", "dataset_name": "traffic.csv"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.client.get("/analysis").status_code, 200)

        performance_page = self.client.get("/performance")
        self.assertEqual(performance_page.status_code, 200)
        self.assertIn(b"Deep Neural Network", performance_page.data)
        self.assertIn(b"traffic.csv", performance_page.data)

        architecture_page = self.client.get("/architecture")
        self.assertEqual(architecture_page.status_code, 200)
        self.assertIn(b"traffic_dnn.keras", architecture_page.data)
        self.assertIn(b"Dense (128)", architecture_page.data)
        self.assertIn(b"Dense (64)", architecture_page.data)
        self.assertIn(b"Dense (32)", architecture_page.data)
        self.assertIn(b"Dropout (0.3)", architecture_page.data)
        self.assertIn(b"Dropout (0.2)", architecture_page.data)
        self.assertIn(b"Dense (1)", architecture_page.data)
        self.assertIn(b"Adam", architecture_page.data)
        self.assertIn(b"Binary Crossentropy", architecture_page.data)

        training_page = self.client.get("/training")
        self.assertEqual(training_page.status_code, 200)
        self.assertIn(b"Early stopping status", training_page.data)
        self.assertIn(b"Training vs. validation accuracy", training_page.data)
        self.assertIn(b"Training vs. validation loss", training_page.data)

        dashboard_page = self.client.get("/")
        self.assertEqual(dashboard_page.status_code, 200)
        self.assertIn(b"70% / 15% / 15%", dashboard_page.data)

        prediction_csv = "duration,protocol\n13,tcp\n14,udp\n"
        response = self.client.post(
            "/predict",
            data={"dataset": (io.BytesIO(prediction_csv.encode()), "new-flows.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 302)
        prediction_page = self.client.get("/predict")
        self.assertEqual(prediction_page.status_code, 200)
        self.assertIn(b"new-flows.csv", prediction_page.data)
        self.assertIn(b"Suspicious Probability", prediction_page.data)
        self.assertIn(b"Confidence", prediction_page.data)
        self.assertIn(b"not guaranteed certainty", prediction_page.data)

    def test_rejects_non_csv_file(self):
        response = self.client.post(
            "/upload",
            data={"dataset": (io.BytesIO(b"not a dataset"), "traffic.exe")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Only .csv files are supported", response.data)

    def test_rejects_invalid_csv_dataset(self):
        response = self.client.post(
            "/upload",
            data={"dataset": (io.BytesIO(b"not a dataset"), "invalid.csv")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"The CSV file has no data rows", response.data)

    def test_synthetic_demo_is_explicitly_labeled(self):
        response = self.client.post("/demo")
        self.assertEqual(response.status_code, 302)
        dashboard = self.client.get("/")
        self.assertIn(b"SYNTHETIC DEMONSTRATION", dashboard.data)
        self.assertIn(b"not real network traffic", dashboard.data)

        arch_page = self.client.get("/architecture")
        self.assertIn(b"SYNTHETIC DEMONSTRATION", arch_page.data)
        training_page = self.client.get("/training")
        self.assertIn(b"SYNTHETIC DEMONSTRATION", training_page.data)

        prediction_page = self.client.get("/predict")
        self.assertIn(b"DEMO MODEL ONLY", prediction_page.data)
        response = self.client.post(
            "/predict",
            data={"dataset": (io.BytesIO(b"duration,protocol\n1,tcp\n"), "new.csv")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertIn(b"Train on a labeled dataset before classifying new records", response.data)


if __name__ == "__main__":
    unittest.main()
