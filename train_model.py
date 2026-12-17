"""Reproducible TensorFlow/Keras Deep Neural Network training and evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if "KERAS_HOME" not in os.environ:
    _default_keras_dir = Path.home() / ".keras"
    try:
        _default_keras_cfg = _default_keras_dir / "keras.json"
        if _default_keras_cfg.exists():
            with _default_keras_cfg.open("r", encoding="utf-8"):
                pass
        elif not os.access(
            _default_keras_dir if _default_keras_dir.exists() else Path.home(), os.W_OK
        ):
            raise PermissionError("Default .keras directory is not writable")
    except OSError:
        os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / ".keras")

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

from evaluation import evaluate_predictions
from preprocessing import (
    DatasetValidationError,
    align_features_for_preprocessing,
    build_preprocessor,
    decode_binary_predictions,
    encode_binary_labels,
    infer_feature_types,
    prepare_dataset,
    read_dataset,
    transform_features,
)


RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
DEFAULT_EPOCHS = 25
DEFAULT_THRESHOLD = 0.5
DEFAULT_MODEL_PATH = Path("models/traffic_dnn.keras")


def resolve_artifact_paths(model_path: str | Path) -> tuple[Path, Path]:
    """Return paths for the saved Keras model and its preprocessing configuration."""
    path = Path(model_path)
    keras_path = path if path.suffix.lower() in {".keras", ".h5"} else path.with_suffix(".keras")
    preprocessor_path = path.with_name(f"{path.stem}_preprocessor.joblib")
    return keras_path, preprocessor_path


def build_dnn_model(
    input_dim: int,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a tabular Deep Neural Network for binary traffic classification."""
    if input_dim < 1:
        raise DatasetValidationError("At least one processed feature is required for the DNN.")

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), name="traffic_features"),
            tf.keras.layers.Dense(128, activation="relu", name="dense_1"),
            tf.keras.layers.Dropout(0.3, name="dropout_1"),
            tf.keras.layers.Dense(64, activation="relu", name="dense_2"),
            tf.keras.layers.Dropout(0.2, name="dropout_2"),
            tf.keras.layers.Dense(32, activation="relu", name="dense_3"),
            tf.keras.layers.Dropout(0.2, name="dropout_3"),
            tf.keras.layers.Dense(1, activation="sigmoid", name="threat_probability"),
        ],
        name="unidirectional_traffic_dnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def _choose_batch_size(num_samples: int, batch_size: int | None) -> int:
    if batch_size is not None:
        return max(1, int(batch_size))
    if num_samples >= 2000:
        return 256
    if num_samples >= 256:
        return 64
    return max(4, min(16, num_samples))


def _compute_balanced_class_weights(y_train_binary: np.ndarray) -> dict[int, float]:
    classes = np.array([0, 1], dtype=np.int32)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train_binary,
    )
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def train_and_evaluate(
    data: pd.DataFrame,
    target_column: str,
    model_path: str | Path | None = None,
    synthetic_demo: bool = False,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int | None = None,
    verbose: int = 0,
) -> dict:
    """Split data without leakage, fit preprocessing on train only, train DNN, and evaluate."""
    prepared = prepare_dataset(data, target_column)
    class_counts = prepared.binary_labels.value_counts()
    if len(class_counts) != 2 or int(class_counts.min()) < 4:
        raise DatasetValidationError(
            "Each binary class needs at least four rows for a stratified train/validation/test split."
        )

    try:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            prepared.features,
            prepared.binary_labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=prepared.binary_labels,
        )
        val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_ratio,
            random_state=RANDOM_STATE,
            stratify=y_train_val,
        )
    except ValueError as exc:
        raise DatasetValidationError(
            "The dataset is too small to create stratified train, validation, and test splits."
        ) from exc

    # Fit scaling and categorical encoding exclusively on the training partition to prevent leakage.
    numeric_columns, categorical_columns = infer_feature_types(X_train)
    preprocessor = build_preprocessor(numeric_columns, categorical_columns)
    X_train_aligned = align_features_for_preprocessing(
        X_train, numeric_columns, categorical_columns
    )
    X_train_processed = np.asarray(
        preprocessor.fit_transform(X_train_aligned), dtype=np.float32
    )
    X_val_processed = transform_features(
        preprocessor, X_val, numeric_columns, categorical_columns
    )
    X_test_processed = transform_features(
        preprocessor, X_test, numeric_columns, categorical_columns
    )

    y_train_binary = encode_binary_labels(y_train)
    y_val_binary = encode_binary_labels(y_val)

    input_dim = int(X_train_processed.shape[1])
    model = build_dnn_model(input_dim=input_dim)
    class_weights = _compute_balanced_class_weights(y_train_binary)
    effective_batch_size = _choose_batch_size(len(X_train_processed), batch_size)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )
    history = model.fit(
        X_train_processed,
        y_train_binary,
        validation_data=(X_val_processed, y_val_binary),
        epochs=max(1, int(epochs)),
        batch_size=effective_batch_size,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=verbose,
    )

    test_probabilities = model.predict(X_test_processed, verbose=0).reshape(-1)
    predictions = decode_binary_predictions(test_probabilities, threshold=DEFAULT_THRESHOLD)
    metrics = evaluate_predictions(y_test, predictions)

    analysis_rows = data.loc[X_test.index].copy()
    analysis_rows["Prediction"] = predictions
    analysis_rows["Actual class"] = y_test

    architecture = {
        "input_dim": input_dim,
        "hidden_layers": [128, 64, 32],
        "activation": "relu",
        "dropout_rates": [0.3, 0.2, 0.2],
        "output_units": 1,
        "output_activation": "sigmoid",
        "optimizer": "Adam",
        "loss": "binary_crossentropy",
    }
    split_sizes = {
        "train": int(len(X_train)),
        "validation": int(len(X_val)),
        "test": int(len(X_test)),
    }
    epochs_trained = len(history.history.get("loss", []))
    training_history = {
        "epochs": list(range(1, epochs_trained + 1)),
        "loss": [float(value) for value in history.history.get("loss", [])],
        "val_loss": [float(value) for value in history.history.get("val_loss", [])],
        "accuracy": [float(value) for value in history.history.get("accuracy", [])],
        "val_accuracy": [float(value) for value in history.history.get("val_accuracy", [])],
        "precision": [float(value) for value in history.history.get("precision", [])],
        "val_precision": [float(value) for value in history.history.get("val_precision", [])],
        "recall": [float(value) for value in history.history.get("recall", [])],
        "val_recall": [float(value) for value in history.history.get("val_recall", [])],
    }

    stopped_early = bool(early_stopping.stopped_epoch > 0)
    best_epoch_num = (
        int(early_stopping.best_epoch) + 1
        if hasattr(early_stopping, "best_epoch") and epochs_trained > 0
        else epochs_trained
    )
    best_val_loss = (
        float(early_stopping.best)
        if hasattr(early_stopping, "best") and np.isfinite(early_stopping.best)
        else (float(training_history["val_loss"][-1]) if training_history["val_loss"] else None)
    )
    requested_epochs = max(1, int(epochs))
    early_stopping_info = {
        "enabled": True,
        "monitor": "val_loss",
        "patience": int(early_stopping.patience),
        "restore_best_weights": True,
        "triggered": stopped_early,
        "stopped_epoch": int(early_stopping.stopped_epoch) + 1 if stopped_early else None,
        "best_epoch": best_epoch_num,
        "best_val_loss": best_val_loss,
        "requested_epochs": requested_epochs,
        "epochs_completed": epochs_trained,
        "status": (
            f"Triggered at epoch {int(early_stopping.stopped_epoch) + 1} "
            f"(restored best weights from epoch {best_epoch_num})"
            if stopped_early
            else f"Completed all {epochs_trained} epochs "
            f"(best validation loss at epoch {best_epoch_num})"
        ),
    }

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    trainable_params = int(sum(int(np.prod(weight.shape)) for weight in model.trainable_weights))
    total_params = int(model.count_params())

    preprocessing_config = {
        "model_type": "Deep Neural Network (DNN)",
        "framework": f"TensorFlow {tf.__version__} / Keras {tf.keras.__version__}",
        "preprocessor": preprocessor,
        "feature_columns": prepared.feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "input_dim": input_dim,
        "target_column": target_column,
        "class_labels": prepared.label_categories,
        "threshold": DEFAULT_THRESHOLD,
        "random_state": RANDOM_STATE,
        "synthetic_demo": synthetic_demo,
        "architecture": architecture,
        "class_weights": class_weights,
        "split_sizes": split_sizes,
        "epochs_trained": epochs_trained,
        "batch_size": effective_batch_size,
        "training_history": training_history,
        "early_stopping": early_stopping_info,
        "trained_at": trained_at,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "num_layers": len(model.layers),
    }

    if model_path is not None:
        keras_path, preprocessor_path = resolve_artifact_paths(model_path)
        keras_path.parent.mkdir(parents=True, exist_ok=True)
        preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
        preprocessing_config["keras_model_filename"] = keras_path.name
        model.save(keras_path)
        joblib.dump(preprocessing_config, preprocessor_path)

    artifact = {
        **preprocessing_config,
        "model": model,
    }

    suspicious = analysis_rows[analysis_rows["Prediction"] == "Suspicious"]
    return {
        "artifact": artifact,
        "metrics": metrics,
        "analysis_rows": analysis_rows,
        "feature_columns": prepared.feature_columns,
        "dropped_feature_columns": prepared.dropped_feature_columns,
        "dropped_rows": prepared.dropped_rows,
        "target_column": target_column,
        "original_label_categories": prepared.label_categories,
        "records_analyzed": len(analysis_rows),
        "normal_count": int((analysis_rows["Prediction"] == "Normal").sum()),
        "suspicious_count": len(suspicious),
        "model_type": "Deep Neural Network (DNN)",
        "framework": preprocessing_config["framework"],
        "architecture": architecture,
        "split_sizes": split_sizes,
        "epochs_trained": epochs_trained,
        "batch_size": effective_batch_size,
        "class_weights": class_weights,
        "training_history": training_history,
        "early_stopping": early_stopping_info,
        "trained_at": trained_at,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "num_layers": len(model.layers),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a TensorFlow/Keras DNN using a labeled CSV dataset."
    )
    parser.add_argument("dataset", type=Path, help="Path to a labeled CSV dataset")
    parser.add_argument("--target", required=True, help="Target/label column name")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the saved Keras DNN model (.keras)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Maximum training epochs (early stopping enabled)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Mini-batch size (auto-selected when omitted)",
    )
    arguments = parser.parse_args()

    try:
        dataset = read_dataset(arguments.dataset)
        result = train_and_evaluate(
            dataset,
            arguments.target,
            arguments.model,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
        )
    except (DatasetValidationError, OSError, ValueError) as exc:
        parser.error(str(exc))

    keras_path, preprocessor_path = resolve_artifact_paths(arguments.model)
    print(json.dumps(result["metrics"], indent=2))
    print(f"\nSaved Keras DNN model to: {keras_path}")
    print(f"Saved preprocessing config to: {preprocessor_path}")


if __name__ == "__main__":
    main()
