"""Prediction and live Keras model inspection utilities."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import pickle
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
import tensorflow as tf

from preprocessing import decode_binary_predictions, transform_features
from train_model import resolve_artifact_paths


class ModelPredictionError(ValueError):
    """Raised when saved-model prediction inputs or artifacts are incompatible."""


def load_model(model_path: str | Path) -> dict:
    """Load the saved Keras DNN model alongside its preprocessing configuration."""
    keras_path, preprocessor_path = resolve_artifact_paths(model_path)
    if not keras_path.is_file():
        raise ModelPredictionError("No trained model is available. Train a model first.")
    if not preprocessor_path.is_file():
        raise ModelPredictionError(
            "The saved preprocessing configuration is missing. Train the model again."
        )

    try:
        artifact = joblib.load(preprocessor_path)
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        ImportError,
        AttributeError,
        TypeError,
        RuntimeError,
        pickle.UnpicklingError,
    ) as exc:
        raise ModelPredictionError(
            "The saved preprocessing configuration could not be loaded."
        ) from exc

    if (
        not isinstance(artifact, dict)
        or "preprocessor" not in artifact
        or not isinstance(artifact.get("feature_columns"), list)
        or not isinstance(artifact.get("numeric_columns"), list)
        or not isinstance(artifact.get("categorical_columns"), list)
    ):
        raise ModelPredictionError("The saved preprocessing artifact is invalid.")

    try:
        model = tf.keras.models.load_model(keras_path)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        raise ModelPredictionError("The saved neural network model could not be loaded.") from exc

    return {
        **artifact,
        "model": model,
    }


def predict_records_with_probabilities(
    model_path: str | Path,
    records: pd.DataFrame,
    *,
    artifact: dict | None = None,
) -> tuple[list[str], list[float], list[float]]:
    """Return predicted labels, suspicious sigmoid probabilities, and class confidence scores."""
    artifact = artifact or load_model(model_path)
    expected_columns = artifact.get("feature_columns", [])
    missing_columns = [column for column in expected_columns if column not in records]
    if missing_columns:
        raise ModelPredictionError(
            "The prediction dataset is missing required feature columns: "
            + ", ".join(missing_columns[:10])
        )

    features = transform_features(
        artifact["preprocessor"],
        records[expected_columns],
        artifact["numeric_columns"],
        artifact["categorical_columns"],
    )
    raw_probabilities = artifact["model"].predict(features, verbose=0)
    suspicious_probs = [
        float(np.clip(prob, 0.0, 1.0))
        for prob in np.asarray(raw_probabilities, dtype=np.float32).reshape(-1)
    ]
    threshold = float(artifact.get("threshold", 0.5))
    predictions = decode_binary_predictions(
        np.asarray(suspicious_probs, dtype=np.float32), threshold=threshold
    )
    confidences = [
        prob if label == "Suspicious" else 1.0 - prob
        for label, prob in zip(predictions, suspicious_probs)
    ]
    return predictions, suspicious_probs, confidences


def predict_records(
    model_path: str | Path,
    records: pd.DataFrame,
    *,
    artifact: dict | None = None,
) -> list[str]:
    """Transform records using saved preprocessing and classify with the Keras DNN."""
    predictions, _, _ = predict_records_with_probabilities(
        model_path, records, artifact=artifact
    )
    return predictions


def _format_loss_name(loss_obj: object) -> str:
    if isinstance(loss_obj, str):
        if loss_obj.lower() == "binary_crossentropy":
            return "Binary Crossentropy"
        return loss_obj
    if loss_obj is None:
        return "Not configured"
    name = getattr(loss_obj, "name", None) or loss_obj.__class__.__name__
    if str(name).lower() == "binary_crossentropy":
        return "Binary Crossentropy"
    return str(name)


def inspect_keras_model(
    model_path: str | Path,
    *,
    artifact: dict | None = None,
) -> dict:
    """Inspect the actual saved TensorFlow/Keras DNN model and preprocessing metadata."""
    keras_path, preprocessor_path = resolve_artifact_paths(model_path)
    loaded = artifact or load_model(model_path)
    model = loaded["model"]

    input_shape = tuple(model.input_shape) if hasattr(model, "input_shape") else None
    input_features = (
        int(input_shape[-1])
        if input_shape and len(input_shape) >= 2 and input_shape[-1] is not None
        else int(loaded.get("input_dim", 0))
    )

    layers: list[dict] = []
    dense_counter = 0
    total_layers = len(model.layers)
    for index, layer in enumerate(model.layers, start=1):
        layer_type = layer.__class__.__name__
        units = int(layer.units) if hasattr(layer, "units") else None
        activation = (
            getattr(layer.activation, "__name__", str(layer.activation))
            if hasattr(layer, "activation")
            else None
        )
        dropout_rate = float(layer.rate) if hasattr(layer, "rate") else None
        output_shape = (
            str(tuple(layer.output.shape))
            if hasattr(layer, "output") and hasattr(layer.output, "shape")
            else "Unknown"
        )
        layer_trainable = int(
            sum(int(np.prod(weight.shape)) for weight in layer.trainable_weights)
        )
        layer_non_trainable = int(
            sum(int(np.prod(weight.shape)) for weight in layer.non_trainable_weights)
        )
        layer_total = int(layer.count_params())

        if index == total_layers and layer_type == "Dense" and units == 1:
            role = "Output Layer"
        elif layer_type == "Dense":
            dense_counter += 1
            role = f"Hidden Layer {dense_counter}"
        elif layer_type == "Dropout":
            role = "Regularization"
        else:
            role = layer_type

        layers.append(
            {
                "index": index,
                "name": layer.name,
                "type": layer_type,
                "role": role,
                "units": units,
                "activation": activation,
                "dropout_rate": dropout_rate,
                "output_shape": output_shape,
                "trainable_params": layer_trainable,
                "non_trainable_params": layer_non_trainable,
                "total_params": layer_total,
            }
        )

    optimizer = getattr(model, "optimizer", None)
    optimizer_name = optimizer.__class__.__name__ if optimizer is not None else "Not configured"
    learning_rate = None
    if optimizer is not None and hasattr(optimizer, "learning_rate"):
        lr_value = optimizer.learning_rate
        try:
            learning_rate = float(lr_value.numpy()) if hasattr(lr_value, "numpy") else float(lr_value)
        except (TypeError, ValueError):
            learning_rate = None

    trainable_params = int(
        sum(int(np.prod(weight.shape)) for weight in model.trainable_weights)
    )
    non_trainable_params = int(
        sum(int(np.prod(weight.shape)) for weight in model.non_trainable_weights)
    )
    total_params = int(model.count_params())

    trained_at = loaded.get("trained_at")
    if not trained_at and keras_path.is_file():
        trained_at = datetime.fromtimestamp(
            keras_path.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S UTC")

    return {
        "framework": loaded.get(
            "framework", f"TensorFlow {tf.__version__} / Keras {tf.keras.__version__}"
        ),
        "model_type": loaded.get("model_type", "Deep Neural Network (DNN)"),
        "model_name": getattr(model, "name", "unidirectional_traffic_dnn"),
        "model_filename": keras_path.name,
        "preprocessor_filename": preprocessor_path.name,
        "input_shape": str(input_shape) if input_shape else f"(None, {input_features})",
        "input_features": input_features,
        "raw_feature_count": len(loaded.get("feature_columns", [])),
        "numeric_feature_count": len(loaded.get("numeric_columns", [])),
        "categorical_feature_count": len(loaded.get("categorical_columns", [])),
        "num_layers": total_layers,
        "layers": layers,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "total_params": total_params,
        "optimizer": optimizer_name,
        "learning_rate": learning_rate,
        "loss": _format_loss_name(getattr(model, "loss", None)),
        "loss_raw": str(getattr(model, "loss", "binary_crossentropy")),
        "threshold": float(loaded.get("threshold", 0.5)),
        "trained_at": trained_at or "Not recorded",
        "synthetic_demo": bool(loaded.get("synthetic_demo", False)),
        "target_column": loaded.get("target_column"),
        "split_sizes": loaded.get("split_sizes"),
        "epochs_trained": loaded.get("epochs_trained"),
        "batch_size": loaded.get("batch_size"),
        "class_weights": loaded.get("class_weights"),
        "early_stopping": loaded.get("early_stopping"),
        "training_history": loaded.get("training_history"),
    }
