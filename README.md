# AI-Based Detection of Cyber Threats in Unidirectional IP Traffic

A Flask-based deep learning application for offline classification of unidirectional IP traffic records as Normal or Suspicious. The project combines dataset validation, leakage-safe preprocessing, TensorFlow/Keras Deep Neural Network (DNN) training, prediction, and a lightweight dashboard for evaluating model performance without capturing live network traffic.

## Problem Statement

Modern network environments generate large volumes of flow records, making it difficult to separate normal traffic from suspicious traffic using manual inspection alone. This project demonstrates a practical and reproducible way to preprocess network flow data, train a supervised Deep Neural Network, and interpret classification results in a controlled academic setting.

## Objectives

- Validate uploaded CSV datasets before training.
- Prepare, scale, and encode tabular feature sets suitable for deep learning without target leakage.
- Train a binary Deep Neural Network classifier (Normal vs Suspicious) using TensorFlow and Keras.
- Address class imbalance during training using balanced class weights.
- Evaluate results using accuracy, precision, recall, F1-score, and confusion matrices.
- Provide a dashboard for analysis, prediction, and performance review.
- Keep the workflow offline and explain that predictions are decision-support signals, not definitive threats.

## Key Features

| Feature | Description |
| --- | --- |
| CSV upload and validation | Accepts labeled CSV files and checks for missing or malformed data. |
| Leakage-safe preprocessing | Splits data into 70% train / 15% validation / 15% test before fitting `SimpleImputer`, `StandardScaler`, and `OneHotEncoder`. |
| TensorFlow/Keras DNN | Tabular neural network with `Input`, `Dense` (ReLU), `Dropout` regularization, and a `Sigmoid` output neuron. |
| Imbalance & early stopping | Uses `Adam`, binary cross-entropy loss, balanced class weights, and validation `EarlyStopping`. |
| Model evaluation | Provides accuracy, precision, recall, F1-score, confusion matrix, and classification report. |
| Saved artifact inference | Saves both the `.keras` DNN model and `_preprocessor.joblib` config for classifying new feature-only CSVs. |
| Flask dashboard | Displays summary cards, analysis tables, threat views, and performance metrics in the browser. |
| Synthetic demo mode | Includes clearly labeled synthetic data to demonstrate the app flow without misrepresenting it as real traffic. |

## DNN Architecture

For processed tabular flow features (`input_dim` features after imputation, scaling, and categorical one-hot encoding):

- **Input layer**: `Input(shape=(input_dim,))`
- **Hidden layer 1**: `Dense(128, activation="relu")` + `Dropout(0.3)`
- **Hidden layer 2**: `Dense(64, activation="relu")` + `Dropout(0.2)`
- **Hidden layer 3**: `Dense(32, activation="relu")` + `Dropout(0.2)`
- **Output layer**: `Dense(1, activation="sigmoid")` (probability of `Suspicious`)
- **Optimizer**: `Adam(learning_rate=1e-3)`
- **Loss function**: `binary_crossentropy`
- **Class imbalance handling**: Balanced class weights (`compute_class_weight("balanced", ...)`) computed from the training partition only
- **Regularization & stopping**: Dropout layers and `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Application | Python, Flask |
| Data processing | pandas, NumPy |
| Preprocessing | scikit-learn (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`), joblib |
| Deep learning | TensorFlow, Keras |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Chart.js |
| Testing | unittest |

### Locally verified environment

The test suite was run successfully with Python 3.13.6 and these installed direct dependencies:

- Flask 3.1.3
- joblib 1.6.0
- NumPy 2.5.4
- pandas 3.0.6
- scikit-learn 1.9.1
- TensorFlow 2.22.0 (includes Keras 3.16.0)

## System Architecture

```text
User uploads labeled CSV
        ↓
Dataset validation and identifier/leakage removal
        ↓
Stratified train (70%) / validation (15%) / test (15%) split (random_state=42)
        ↓
Fit StandardScaler + OneHotEncoder on training split only
        ↓
TensorFlow/Keras DNN training (Adam, binary cross-entropy, class weights, EarlyStopping)
        ↓
Saved .keras DNN model + _preprocessor.joblib configuration
        ↓
Flask dashboard for analysis, predictions, and performance metrics
```

## Project Folder Structure

```text
cyber-security/
|-- .gitignore
|-- README.md
|-- app.py
|-- demo_data.py
|-- evaluation.py
|-- predict.py
|-- preprocessing.py
|-- requirements.txt
|-- train_model.py
|-- datasets/
|   |-- .gitkeep
|   `-- README.md
|-- models/
|   |-- .gitkeep
|   `-- README.md
|-- static/
|   |-- css/
|   |   `-- style.css
|   `-- js/
|       `-- dashboard.js
|-- templates/
|   |-- about.html
|   |-- analysis.html
|   |-- architecture.html
|   |-- base.html
|   |-- index.html
|   |-- performance.html
|   |-- predict.html
|   |-- threats.html
|   |-- training.html
|   `-- upload.html
`-- tests/
    |-- test_prediction.py
    |-- test_preprocessing.py
    `-- test_routes.py
```

## Installation

### Prerequisites

- Python 3.10+
- pip
- Windows, Linux, or macOS

### Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# or .\.venv\Scripts\Activate.ps1  # Windows PowerShell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows Note:** TensorFlow wheels contain deeply nested C++ header paths. If `pip install -r requirements.txt` fails with a path length `FileNotFoundError` inside a nested folder, enable Windows Long Paths or install from a shorter path mapping (e.g. `subst`).

## Dataset Setup

This project is designed for offline CSV-based analysis. It does not capture live traffic or connect to external monitoring systems.

### Official dataset sources

- [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

### Notes

- Use a flow or network-record CSV with at least one feature column and a label column.
- CSV uploads are limited to 50 MB and 200,000 rows.
- Review the original dataset documentation and label mappings before training.
- No dataset is included in this repository. Local uploaded CSVs are ignored by Git; do not commit private or restricted network data.
- The local results metadata names an `UNSW_NB15_testing-set.csv` input, but the dataset itself is not present to verify its provenance. Obtain data from the official source and check its terms before use or redistribution.
- Synthetic demo data (`demo_data.py`) is included only to show the application workflow. It must never be mistaken for real network traffic or actual cyber-attack samples.

### Uploading CSV files

For model training, open **Dataset upload** (`/upload`), select a labeled `.csv` file, confirm the target column, and start training. For inference, first train a model using a labeled dataset, then open **Run predictions** (`/predict`) and upload a feature-only `.csv` with the same required feature columns. The application rejects non-CSV files and enforces the upload and row limits above.

## Model Training

Place a labeled dataset in the `datasets/` directory and run:

```bash
python train_model.py datasets/your_dataset.csv --target Label --model models/traffic_dnn.keras
```

The script:

- reads the CSV with validation checks,
- removes identifiers and leakage-prone columns,
- splits data into stratified train (70%), validation (15%), and test (15%) sets,
- fits `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` on the training set only,
- trains the TensorFlow/Keras DNN with Adam, binary cross-entropy loss, and balanced class weights,
- saves the `.keras` model and `_preprocessor.joblib` configuration,
- prints held-out test evaluation metrics.

The application needs both saved artifacts to make predictions. The repository includes the reviewed `models/traffic_dnn.keras` model and matching `models/traffic_dnn_preprocessor.joblib` artifact, so the prediction workflow is available after deployment without a local training step. Training from the UI replaces both files in the running instance. The reported sigmoid value uses a 0.5 decision threshold and should not be interpreted as a calibrated probability or a confirmed threat.

## Application Execution

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

### Web workflow (Running the Project Demo)

1. Upload a labeled CSV dataset (or click **Run synthetic demo** for a clearly labeled toy-data walkthrough).
2. Confirm the target/label column.
3. Train and evaluate the Deep Neural Network.
4. Open **Deep Learning Architecture** (`/architecture`) to inspect the live Keras model layers, input shape, trainable parameters, optimizer, and loss function.
5. Open **Model training** (`/training`) to inspect epoch-by-epoch training/validation accuracy, loss curves, and early stopping status.
6. Review **Model performance** (`/performance`) for held-out test metrics, confusion matrix, and classification report.
7. Upload new feature-only CSV records on **Run predictions** (`/predict`) to view predicted classes (`Normal` / `Suspicious`) alongside sigmoid probability scores.

### Dashboard Pages

- **Overview** (`/`): Summary metrics, held-out class distribution chart, and recent suspicious predictions.
- **Dataset upload** (`/upload`): CSV validation, target column selection, and synthetic demonstration launcher.
- **Model training** (`/training`): Epoch-by-epoch training/validation accuracy and loss charts, early stopping status, and training configuration.
- **Deep Learning Architecture** (`/architecture`): Live TensorFlow/Keras layer topology diagram, trainable parameter breakdown chart, and model metadata.
- **Traffic analysis** (`/analysis`): Filterable held-out test records table.
- **Run predictions** (`/predict`): Unlabeled CSV inference showing predicted class, suspicious probability, and confidence score.
- **Threat detection** (`/threats`): Searchable view of records flagged as suspicious.
- **Model performance** (`/performance`): Accuracy, precision, recall, F1-score, confusion matrix, and classification report.
- **About** (`/about`): Methodology, label mapping, and responsible-use limitations.
- **Project demonstration** (`/demonstration`): Exhibition page with an animated walkthrough and links to the live workflow.

## Render Deployment

The repository includes `render.yaml`, `Procfile`, and `runtime.txt`. Render installs `requirements.txt` and starts the Flask app with Gunicorn, binding to Render's `PORT` environment variable. The health check uses `/demonstration`. The Keras model and its joblib preprocessing artifact are committed together so a fresh instance can serve predictions immediately.

The app accepts CSV uploads up to 50 MB. Uploads, newly trained models, and generated results are written under `datasets/` and `models/` in the service filesystem. Render's default service filesystem is ephemeral: these runtime writes can disappear after a restart or deploy, and separate instances do not share them. The committed model pair is restored on a fresh deploy, but user uploads, generated results, and models trained through the UI are not durable. Use a persistent disk and configure the application paths to it if those writes must survive; ensure a single service instance handles writes to that disk. This repository's default configuration is intended for an exhibition/demo deployment.

## Model Evaluation

The application evaluates performance on the held-out 15% test split and reports:

- Accuracy
- Precision for the Suspicious class
- Recall for the Suspicious class
- F1-score for the Suspicious class
- Confusion matrix
- Classification report

These metrics are helpful for local experimentation and academic demonstration, but they should not be treated as real-world detection guarantees. Results from the synthetic demo are illustrative only and do not measure performance on real traffic.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

- This is a local prototype, not a production IDS deployment.
- It uses offline CSV data rather than live packet capture.
- Synthetic demo data is intentionally illustrative and not representative of real traffic.
- The model is binary only (Normal vs Suspicious).
- Classification results require human verification before action is taken.

## Future Enhancements

- Add support for multiclass attack-type detection.
- Integrate real-time anomaly detection workflows.
- Add model explainability and SHAP-style insights.
- Support broader dataset formats and ingestion pipelines.
- Add database-backed history, alerts, and user authentication.
- Improve deployment packaging for cloud or containerized environments.

## Author and Repository

- **Author:** Nidhishree Bai
- **Repository:** [nidhishreebai-gif/cyber-security](https://github.com/nidhishreebai-gif/cyber-security)
- Use only datasets you are authorized to process, and do not publish sensitive personal or enterprise network data.
