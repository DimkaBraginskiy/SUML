import json
import os
import tempfile
from pathlib import Path

import cloudpickle
import joblib
import matplotlib
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_VERSION = "v1.0.0"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
RANDOM_STATE = 42

APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_PATH = APP_DIR / "model.joblib"
META_PATH = APP_DIR / "model_meta.json"

PIP_REQUIREMENTS = [
    f"scikit-learn=={sklearn.__version__}",
    f"cloudpickle=={cloudpickle.__version__}",
]


def build_candidates():
    # Scale-sensitive models get a StandardScaler inside a Pipeline, so the saved
    # model carries its own preprocessing into the Streamlit app.
    return [
        {
            "name": "Random Forest",
            "params": {"n_estimators": 100, "max_depth": None, "random_state": RANDOM_STATE},
            "build": lambda p: RandomForestClassifier(**p),
            "scaled": False,
        },
        {
            "name": "Logistic Regression",
            "params": {"C": 1.0, "max_iter": 200},
            "build": lambda p: LogisticRegression(**p),
            "scaled": True,
        },
        {
            "name": "SVM",
            # probability=True so predict_proba exists and multiclass ROC-AUC can be computed
            "params": {"C": 1.0, "kernel": "rbf", "probability": True, "random_state": RANDOM_STATE},
            "build": lambda p: SVC(**p),
            "scaled": True,
        },
        {
            "name": "KNN",
            "params": {"n_neighbors": 5, "weights": "uniform"},
            "build": lambda p: KNeighborsClassifier(**p),
            "scaled": True,
        },
    ]


def make_model(candidate):
    classifier = candidate["build"](candidate["params"])
    if candidate["scaled"]:
        return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])
    return classifier


def evaluate(model, X, y):
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "precision_macro": precision_score(y, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, y_pred, average="macro", zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        metrics["roc_auc_ovr_macro"] = roc_auc_score(
            y, model.predict_proba(X), multi_class="ovr", average="macro"
        )
    return metrics, y_pred


def save_confusion_matrix(y_true, y_pred, labels, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=labels, ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    species = list(iris.target_names)

    # 60% train / 20% validation / 20% test, stratified and reproducible.
    # Models are compared on the validation split; the test split is used once,
    # for the winner only, after the choice has been made.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )
    print(f"Split: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")

    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"Tracking URI: {TRACKING_URI}")
    print(f"Experiment:   {EXPERIMENT_NAME} (id {experiment.experiment_id})\n")

    results = []
    for candidate in build_candidates():
        name = candidate["name"]
        model = make_model(candidate)
        model.fit(X_train, y_train)
        metrics, y_pred = evaluate(model, X_val, y_val)

        with mlflow.start_run(run_name=name) as run, tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mlflow.set_tags({
                "version": PROJECT_VERSION,
                "model_name": name,
                "dataset": "iris",
                "metrics_split": "validation",
            })
            mlflow.log_params(candidate["params"])
            mlflow.log_param("scaler", "StandardScaler" if candidate["scaled"] else "none")
            mlflow.log_metrics(metrics)
            if "roc_auc_ovr_macro" not in metrics:
                mlflow.set_tag("roc_auc", "not calculated (no predict_proba)")

            cm_path = tmp / "confusion_matrix.png"
            save_confusion_matrix(y_val, y_pred, species, f"{name} (validation)", cm_path)
            mlflow.log_artifact(str(cm_path))

            report_path = tmp / "classification_report.txt"
            report_path.write_text(classification_report(y_val, y_pred, target_names=species, digits=4))
            mlflow.log_artifact(str(report_path))

            joblib_path = tmp / "model.joblib"
            joblib.dump(model, joblib_path)
            mlflow.log_artifact(str(joblib_path))

            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=infer_signature(X_val, model.predict(X_val)),
                input_example=X_val[:2],
                # The default skops format rejects RandomForest/KNN internals unless each
                # type is whitelisted; these models come from this script, so cloudpickle is fine.
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                # Explicit requirements skip MLflow's slow dependency inference.
                pip_requirements=PIP_REQUIREMENTS,
            )

        results.append({
            "name": name,
            "model": model,
            "metrics": metrics,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
        })
        roc = metrics.get("roc_auc_ovr_macro")
        roc_text = f"{roc:.4f}" if roc is not None else "n/a"
        print(f"{name:<20} acc={metrics['accuracy']:.4f}  f1_macro={metrics['f1_macro']:.4f}  roc_auc={roc_text}")

    # Highest F1-macro wins. Iris validation has only 30 flowers, so ties are common:
    # they are broken by ROC-AUC, and after that max() keeps the earlier candidate.
    best = max(
        results,
        key=lambda r: (r["metrics"]["f1_macro"], r["metrics"].get("roc_auc_ovr_macro", -1.0)),
    )
    print(f"\nBest model: {best['name']} (f1_macro={best['metrics']['f1_macro']:.4f})")

    test_metrics, _ = evaluate(best["model"], X_test, y_test)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("selected", "true")
    print(f"Test accuracy of the selected model: {test_metrics['accuracy']:.4f}")

    version = mlflow.register_model(best["model_uri"], REGISTERED_MODEL_NAME)
    print(f"Registered {REGISTERED_MODEL_NAME} version {version.version}")

    APP_DIR.mkdir(exist_ok=True)
    joblib.dump(best["model"], MODEL_PATH)
    meta = {
        "best_model": best["name"],
        "metrics": {k: round(v, 4) for k, v in best["metrics"].items()},
        "metrics_split": "validation",
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "mlflow_run_id": best["run_id"],
        "mlflow_experiment_id": experiment.experiment_id,
        "registered_model": REGISTERED_MODEL_NAME,
        "registry_version": int(version.version),
        "version": PROJECT_VERSION,
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Saved {MODEL_PATH.name} and {META_PATH.name} to {APP_DIR}")

    reloaded = joblib.load(MODEL_PATH)
    sample = [[5.1, 3.5, 1.4, 0.2]]
    print(f"Reload check: {sample[0]} -> {species[reloaded.predict(sample)[0]]}")


if __name__ == "__main__":
    main()
