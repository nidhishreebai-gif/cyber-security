import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from predict import (
    ModelPredictionError,
    inspect_keras_model,
    load_model,
    predict_records,
    predict_records_with_probabilities,
)
from preprocessing import DatasetValidationError
from train_model import build_dnn_model, resolve_artifact_paths, train_and_evaluate
import tensorflow as tf


class PredictionTests(unittest.TestCase):
    def test_dnn_architecture_and_compile_configuration(self):
        model = build_dnn_model(input_dim=8)
        self.assertIsInstance(model, tf.keras.Model)
        self.assertEqual(model.input_shape, (None, 8))
        self.assertEqual(model.output_shape, (None, 1))

        dense_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
        dropout_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)]
        self.assertGreaterEqual(len(dense_layers), 4)  # 3 hidden + 1 output
        self.assertGreaterEqual(len(dropout_layers), 3)
        for hidden in dense_layers[:-1]:
            self.assertEqual(hidden.activation.__name__, "relu")
        self.assertEqual(dense_layers[-1].activation.__name__, "sigmoid")
        self.assertIsInstance(model.optimizer, tf.keras.optimizers.Adam)
        self.assertEqual(model.loss, "binary_crossentropy")

    def test_training_saves_keras_model_and_preprocessor_and_predicts_consistently(self):
        frame = pd.DataFrame(
            {
                "duration": list(range(24)),
                "protocol": ["tcp", "udp"] * 12,
                "label": ["BENIGN", "Attack"] * 12,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "traffic_dnn.keras"
            result = train_and_evaluate(frame, "label", model_path, epochs=4)
            keras_path, prep_path = resolve_artifact_paths(model_path)

            self.assertTrue(keras_path.is_file())
            self.assertTrue(prep_path.is_file())
            self.assertEqual(result["model_type"], "Deep Neural Network (DNN)")
            self.assertEqual(
                sum(result["split_sizes"].values()),
                len(frame),
            )
            self.assertGreater(result["split_sizes"]["train"], 0)
            self.assertGreater(result["split_sizes"]["validation"], 0)
            self.assertGreater(result["split_sizes"]["test"], 0)

            loaded = load_model(model_path)
            self.assertIsInstance(loaded["model"], tf.keras.Model)
            self.assertEqual(loaded["feature_columns"], ["duration", "protocol"])

            test_records = result["analysis_rows"][["duration", "protocol"]]
            predictions = predict_records(model_path, test_records, artifact=loaded)

            # Also verify unseen protocol and missing numeric values work cleanly.
            edge_records = pd.DataFrame(
                {
                    "duration": [np.nan, 15.0],
                    "protocol": ["icmp", "tcp"],
                }
            )
            edge_predictions = predict_records(model_path, edge_records, artifact=loaded)

        self.assertEqual(len(predictions), result["records_analyzed"])
        self.assertTrue(set(predictions).issubset({"Normal", "Suspicious"}))
        self.assertEqual(len(edge_predictions), 2)
        self.assertTrue(set(edge_predictions).issubset({"Normal", "Suspicious"}))
        self.assertEqual(result["metrics"]["classes"], ["Normal", "Suspicious"])
        self.assertIn("confusion_matrix", result["metrics"])

    def test_inspect_keras_model_and_probability_predictions(self):
        frame = pd.DataFrame(
            {
                "duration": list(range(24)),
                "protocol": ["tcp", "udp", "icmp"] * 8,
                "label": ["BENIGN", "Attack"] * 12,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "traffic_dnn.keras"
            result = train_and_evaluate(frame, "label", model_path, epochs=4)

            history = result["training_history"]
            self.assertEqual(len(history["epochs"]), result["epochs_trained"])
            self.assertEqual(len(history["loss"]), result["epochs_trained"])
            self.assertEqual(len(history["val_loss"]), result["epochs_trained"])
            self.assertEqual(len(history["accuracy"]), result["epochs_trained"])
            self.assertEqual(len(history["val_accuracy"]), result["epochs_trained"])
            self.assertTrue(result["early_stopping"]["enabled"])
            self.assertGreaterEqual(result["early_stopping"]["best_epoch"], 1)

            model_info = inspect_keras_model(model_path)
            self.assertEqual(model_info["model_filename"], "traffic_dnn.keras")
            self.assertEqual(model_info["model_type"], "Deep Neural Network (DNN)")
            self.assertIn("TensorFlow", model_info["framework"])
            self.assertEqual(model_info["input_features"], 4)  # 1 numeric + 3 protocols
            self.assertEqual(model_info["optimizer"], "Adam")
            self.assertEqual(model_info["loss"], "Binary Crossentropy")
            self.assertEqual(
                model_info["trainable_params"],
                sum(layer["trainable_params"] for layer in model_info["layers"]),
            )
            self.assertGreater(model_info["trainable_params"], 0)
            self.assertEqual(len(model_info["layers"]), 7)

            test_records = result["analysis_rows"][["duration", "protocol"]]
            labels, probs, confidences = predict_records_with_probabilities(
                model_path, test_records
            )
            self.assertEqual(len(labels), len(test_records))
            self.assertEqual(len(probs), len(test_records))
            self.assertEqual(len(confidences), len(test_records))
            for label, prob, conf in zip(labels, probs, confidences):
                self.assertIn(label, ("Normal", "Suspicious"))
                self.assertGreaterEqual(prob, 0.0)
                self.assertLessEqual(prob, 1.0)
                self.assertGreaterEqual(conf, 0.5 - 1e-6)
                self.assertLessEqual(conf, 1.0)

    def test_class_imbalance_weights_favor_minority_class(self):
        frame = pd.DataFrame(
            {
                "duration": list(range(25)),
                "protocol": ["tcp"] * 20 + ["udp"] * 5,
                "label": ["BENIGN"] * 20 + ["Attack"] * 5,
            }
        )
        result = train_and_evaluate(frame, "label", epochs=2)
        weights = result["class_weights"]
        self.assertGreater(weights[1], weights[0])

    def test_requires_minimum_rows_per_class_for_three_way_split(self):
        frame = pd.DataFrame(
            {
                "duration": [1, 2, 3, 4, 5, 6],
                "label": ["BENIGN", "BENIGN", "BENIGN", "Attack", "Attack", "Attack"],
            }
        )
        with self.assertRaises(DatasetValidationError):
            train_and_evaluate(frame, "label", epochs=2)

    def test_prediction_errors_for_missing_model_or_missing_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing_dnn.keras"
            with self.assertRaises(ModelPredictionError):
                load_model(missing_path)

            frame = pd.DataFrame(
                {
                    "duration": list(range(20)),
                    "protocol": ["tcp", "udp"] * 10,
                    "label": ["BENIGN", "Attack"] * 10,
                }
            )
            model_path = Path(directory) / "traffic_dnn.keras"
            train_and_evaluate(frame, "label", model_path, epochs=2)
            with self.assertRaises(ModelPredictionError):
                predict_records(model_path, pd.DataFrame({"duration": [1.0]}))


if __name__ == "__main__":
    unittest.main()
