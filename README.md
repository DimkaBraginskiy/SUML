# SUML

## Deliverable 1 - Iris classifier

`project/train_model.py` loads the Iris dataset, trains a logistic regression
classifier, evaluates it, saves it to `project/model.joblib`, and reloads it to check
that the predictions are identical.

### Requirements

- Python 3.10 or newer
- Packages listed in `requirements.txt` (numpy, scikit-learn, joblib)

### Run

```bash
git clone <repo-url>
cd SUML

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
python Deliveralbe1/train_model.py
```

The script needs no external data (the dataset ships with scikit-learn).
It writes `project/model.joblib` to the directory you run it from.

## Deliverable 5 - Experiment tracking with MLflow

`project/train_model.py` now trains four classifiers (Random Forest, Logistic
Regression, SVM, KNN) on the same stratified split (60% train / 20% validation /
20% test), logs each one as a run in the MLflow experiment `iris-model-zoo`,
picks the highest validation F1-macro (ties broken by ROC-AUC), registers the
winner as `IrisModel`, and writes `project/app/model.joblib` and
`project/app/model_meta.json` for the Streamlit app.

```bash
pip install -r requirements-dev.txt

# terminal 1, from the repository root (keep it running)
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1

# terminal 2
cd project
python train_model.py
streamlit run app/app.py
```

MLflow UI: http://localhost:5000. `--workers 1` avoids SQLite lock timeouts on
Windows. Set `MLFLOW_TRACKING_URI` to log somewhere else (CI uses
`sqlite:///mlflow.db` because there is no server on the runner).
