# Model artifacts

Training a labeled dataset creates the Keras model (`traffic_dnn.keras`) and its preprocessing configuration (`traffic_dnn_preprocessor.joblib`) in this directory by default. Both are required for prediction and are generated locally rather than tracked in Git.

After cloning the repository, install the dependencies and train a model before using the prediction workflow. Runtime summaries, analysis CSVs, uploaded data, and trained artifacts are excluded by `.gitignore`. Do not add a model artifact unless its provenance, size, and distribution rights have been reviewed.
