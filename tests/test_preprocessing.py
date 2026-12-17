import unittest

import numpy as np
import pandas as pd

from preprocessing import (
    DatasetValidationError,
    align_features_for_preprocessing,
    build_preprocessor,
    decode_binary_predictions,
    encode_binary_labels,
    infer_feature_types,
    prepare_dataset,
    suggest_target_column,
    transform_features,
)


class PreprocessingTests(unittest.TestCase):
    def test_maps_common_binary_labels_and_excludes_identifiers(self):
        frame = pd.DataFrame(
            {
                "Flow ID": ["a", "b", "c", "d"],
                "Protocol": ["tcp", "udp", "tcp", "udp"],
                "Flow Duration": [10, 20, 30, 40],
                "Label": ["BENIGN", "DoS", "BENIGN", "DoS"],
            }
        )
        prepared = prepare_dataset(frame, "Label")
        self.assertEqual(prepared.binary_labels.tolist(), ["Normal", "Suspicious", "Normal", "Suspicious"])
        self.assertEqual(prepared.feature_columns, ["Protocol", "Flow Duration"])
        self.assertEqual(prepared.dropped_feature_columns, ["Flow ID"])

    def test_requires_both_binary_classes(self):
        frame = pd.DataFrame({"feature": [1, 2, 3], "label": ["normal"] * 3})
        with self.assertRaises(DatasetValidationError):
            prepare_dataset(frame, "label")

    def test_target_suggestion_is_conservative(self):
        self.assertEqual(suggest_target_column(["bytes", "Label"]), "Label")
        self.assertIsNone(suggest_target_column(["source_port", "duration"]))

    def test_preprocessor_scales_numeric_and_encodes_categorical_consistently(self):
        train_df = pd.DataFrame(
            {
                "duration": [10.0, 20.0, 30.0, 40.0],
                "protocol": ["tcp", "udp", "tcp", "udp"],
            }
        )
        numeric_cols, categorical_cols = infer_feature_types(train_df)
        self.assertEqual(numeric_cols, ["duration"])
        self.assertEqual(categorical_cols, ["protocol"])

        preprocessor = build_preprocessor(numeric_cols, categorical_cols)
        aligned_train = align_features_for_preprocessing(train_df, numeric_cols, categorical_cols)
        X_train = np.asarray(preprocessor.fit_transform(aligned_train), dtype=np.float32)

        self.assertEqual(X_train.shape, (4, 3))
        self.assertAlmostEqual(float(X_train[:, 0].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(X_train[:, 0].std()), 1.0, places=5)

        test_df = pd.DataFrame(
            {
                "duration": [25.0, np.nan],
                "protocol": ["icmp", "tcp"],
            }
        )
        X_test = transform_features(preprocessor, test_df, numeric_cols, categorical_cols)
        self.assertEqual(X_test.dtype, np.float32)
        self.assertEqual(X_test.shape, (2, 3))
        # Unseen category 'icmp' encodes to all-zero one-hot vector without error.
        self.assertEqual(X_test[0, 1:].tolist(), [0.0, 0.0])

    def test_binary_label_encoding_and_decoding(self):
        encoded = encode_binary_labels(pd.Series(["Normal", "Suspicious", "Normal"]))
        self.assertEqual(encoded.tolist(), [0, 1, 0])
        decoded = decode_binary_predictions(np.array([0.1, 0.5, 0.9]), threshold=0.5)
        self.assertEqual(decoded, ["Normal", "Suspicious", "Suspicious"])


if __name__ == "__main__":
    unittest.main()
