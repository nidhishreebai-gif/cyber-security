# Dataset directory

Place authorized CSV datasets here for local training or upload them through the Flask application. Dataset files are intentionally excluded from Git to avoid publishing private, sensitive, or license-restricted traffic data.

No dataset is bundled with this repository. Suggested official sources:

- [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

Review the source documentation and usage terms before downloading, processing, or redistributing a dataset. The application accepts CSV files up to 50 MB and 200,000 rows; training files need a target label column.
