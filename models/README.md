# Model artifacts

Training a labeled dataset creates the Keras model (`traffic_dnn.keras`) and its preprocessing configuration (`traffic_dnn_preprocessor.joblib`) in this directory by default. Both are required for prediction. The currently reviewed pair is tracked in Git so a clean checkout and Render build have a usable model immediately.

Runtime summaries, analysis CSVs, and uploaded data are excluded by `.gitignore`. Replacing the tracked model files locally requires reviewing the model's provenance, size, and distribution rights and committing the Keras file and matching preprocessor together. On Render, uploads and generated results use ephemeral service storage unless a persistent disk is configured.
