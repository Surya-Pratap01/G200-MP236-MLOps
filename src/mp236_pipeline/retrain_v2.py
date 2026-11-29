import hashlib
import json
import shutil
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parents[2]
PARAMS_PATH = BASE_DIR / "params.yaml"
RAW_TRAIN_PATH = BASE_DIR / "data" / "raw" / "train.csv"
CLEAN_TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_cleaned.csv"
LATER_PATH = BASE_DIR / "data" / "raw" / "later.csv"
V1_MODEL_PATH = BASE_DIR / "models" / "v1_model.joblib"
CHAMPION_MODEL_PATH = BASE_DIR / "models" / "model.joblib"
MODEL_META_PATH = BASE_DIR / "models" / "model_meta.json"
MLFLOW_DB_PATH = BASE_DIR / "mlflow.db"
PORTABLE_V2_PATH = BASE_DIR / "models" / "registered_v2"

MODEL_NAME = "MP236_EV_Energy_Prediction_Model"
PORTABLE_PATH_TAG = "portable_artifact_path"
PORTABLE_HASH_TAG = "portable_model_sha256"
PORTABLE_ID_TAG = "portable_model_id"
EXPECTED_TRAIN_SHA256 = (
    "ebd05b68a4971458c13ffbf3098b7db7"
    "e027300ae66fce6a76ed3d85cbdb04c0"
)

FEATURES = [
    "battery_start_pct",
    "session_minutes",
    "charger_kw",
    "temp_c",
    "vehicle_age_yr",
    "queue_before",
    "vehicle",
    "station_type",
]
NUMERIC_FEATURES = FEATURES[:6]
CATEGORICAL_FEATURES = FEATURES[6:]


def local_path_from_artifact_location(location: str) -> Path:
    """Resolve MLflow's local artifact URI, including the project's old Windows URI."""
    path_text = location.removeprefix("file:")
    path = Path(path_text)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def load_registered_v2(client: MlflowClient):
    """Load Version 2's registered artifact, using a checked-in portable copy if needed."""
    version = client.get_model_version(MODEL_NAME, "2")
    model_id = version.source.removeprefix("models:/").split("/", 1)[0]
    logged_model = client.get_logged_model(model_id)

    tagged_path = version.tags.get(PORTABLE_PATH_TAG)
    bundle_path = BASE_DIR / tagged_path if tagged_path else PORTABLE_V2_PATH
    expected_hash = version.tags.get(PORTABLE_HASH_TAG)
    tagged_model_id = version.tags.get(PORTABLE_ID_TAG)

    if (
        bundle_path.is_dir()
        and expected_hash
        and tagged_model_id == model_id
        and hashlib.sha256((bundle_path / "model.skops").read_bytes()).hexdigest()
        == expected_hash
    ):
        return mlflow.sklearn.load_model(str(bundle_path))

    source_path = local_path_from_artifact_location(logged_model.artifact_location)
    if not source_path.is_dir():
        raise FileNotFoundError(
            "Registered V2 artifact is unavailable and its checked-in portable copy "
            f"is missing or invalid. Expected artifact at {bundle_path}."
        )

    if bundle_path.exists():
        shutil.rmtree(bundle_path)
    shutil.copytree(source_path, bundle_path)
    model_hash = hashlib.sha256((bundle_path / "model.skops").read_bytes()).hexdigest()
    relative_bundle_path = bundle_path.relative_to(BASE_DIR).as_posix()
    client.set_model_version_tag(MODEL_NAME, "2", PORTABLE_PATH_TAG, relative_bundle_path)
    client.set_model_version_tag(MODEL_NAME, "2", PORTABLE_HASH_TAG, model_hash)
    client.set_model_version_tag(MODEL_NAME, "2", PORTABLE_ID_TAG, model_id)
    return mlflow.sklearn.load_model(str(bundle_path))


def make_v2_pipeline(model_settings: dict, random_state: int) -> Pipeline:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=model_settings["n_estimators"],
            max_depth=model_settings["max_depth"],
            min_samples_split=model_settings["min_samples_split"],
            min_samples_leaf=model_settings["min_samples_leaf"],
            random_state=random_state,
            n_jobs=-1,
        )),
    ])


def main():
    with PARAMS_PATH.open(encoding="utf-8") as f:
        params = yaml.safe_load(f)

    train_hash = hashlib.sha256(RAW_TRAIN_PATH.read_bytes()).hexdigest()
    if train_hash != EXPECTED_TRAIN_SHA256:
        raise ValueError(f"train.csv hash mismatch: {train_hash}")

    train = pd.read_csv(CLEAN_TRAIN_PATH)
    later = pd.read_csv(LATER_PATH)
    if len(train) != 1000 or len(later) != 300:
        raise ValueError(
            f"Expected 1000 train and 300 later rows; got {len(train)} and {len(later)}"
        )

    # later.csv is already clean. Sort and split it without reapplying the
    # training-data cleaning transformations.
    later["date"] = pd.to_datetime(later["date"])
    later = later.sort_values("date", kind="mergesort").reset_index(drop=True)
    later_train = later.iloc[:210].copy()
    check = later.iloc[210:].copy()

    target = params["target_column"]
    training_rows = pd.concat([train, later_train], ignore_index=True)
    X_train = training_rows[FEATURES]
    y_train = training_rows[target]
    X_check = check[FEATURES]
    y_check = check[target]
    if len(X_train) != 1210 or len(X_check) != 90:
        raise ValueError(
            f"Expected 1210 fit rows and 90 check rows; got {len(X_train)} and {len(X_check)}"
        )

    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    try:
        client.get_registered_model(MODEL_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Could not find registered model {MODEL_NAME!r}; V1 must exist before V2."
        ) from exc

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    version_numbers = {str(version.version) for version in versions}
    if "1" not in version_numbers:
        raise RuntimeError("The registry does not contain expected V1 / Version 1.")
    if not V1_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Preserved V1 model not found: {V1_MODEL_PATH}")
    v1_model = joblib.load(V1_MODEL_PATH)

    experiment_name = params["mlflow"]["experiment_name"]
    model_settings = params["model"]
    random_state = params["training"]["random_state"]
    run_id = None

    if "2" in version_numbers:
        # A registered V2 is authoritative: do not train, log a new run, or
        # export a different in-memory model on reruns.
        v2_model = load_registered_v2(client)
        print("Loaded registered V2 / Version 2; skipping training and new MLflow run.")
    else:
        v2_model = make_v2_pipeline(model_settings, random_state)
        v2_model.fit(X_train, y_train)

        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="stage4_v2_chronological") as run:
            mlflow.log_params({
                "model_name": model_settings["name"],
                "n_estimators": model_settings["n_estimators"],
                "max_depth": model_settings["max_depth"],
                "min_samples_split": model_settings["min_samples_split"],
                "min_samples_leaf": model_settings["min_samples_leaf"],
                "random_state": random_state,
                "v2_training_rows": len(X_train),
                "v2_check_rows": len(X_check),
                "later_training_rows": 210,
                "data_sha256": train_hash,
                "later_sha256": hashlib.sha256(LATER_PATH.read_bytes()).hexdigest(),
            })
            mlflow.sklearn.log_model(
                sk_model=v2_model,
                name="v2_model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree",
                ],
            )
            run_id = run.info.run_id

        registered_v2 = mlflow.register_model(
            model_uri=f"runs:/{run_id}/v2_model",
            name=MODEL_NAME,
            await_registration_for=300,
        )
        if str(registered_v2.version) != "2":
            raise RuntimeError(
                f"Expected V2 to register as Version 2, got {registered_v2.version}"
            )
        v2_model = load_registered_v2(client)

    # Score the actual registered V2 and the preserved V1 on the same check rows.
    mae_v1 = float(mean_absolute_error(y_check, v1_model.predict(X_check)))
    mae_v2 = float(mean_absolute_error(y_check, v2_model.predict(X_check)))
    promote = mae_v2 <= 0.88 * mae_v1

    if run_id is not None:
        # Log metrics from the model reloaded from its registered Version 2.
        client.log_metric(run_id, "mae_v1_on_check", mae_v1)
        client.log_metric(run_id, "mae_v2_on_check", mae_v2)

    champion_version = "2" if promote else "1"
    client.set_registered_model_alias(MODEL_NAME, "champion", champion_version)
    champion_model = v2_model if promote else v1_model

    joblib.dump(champion_model, CHAMPION_MODEL_PATH)
    MODEL_META_PATH.write_text(
        json.dumps({
            "model_name": MODEL_NAME,
            "model_version": champion_version,
            "source_uri": f"models:/{MODEL_NAME}@champion",
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"V1 MAE on same 90 rows: {mae_v1:.6f}")
    print(f"V2 MAE on same 90 rows: {mae_v2:.6f}")
    print(f"Promotion decision: {'promote' if promote else 'keep'}")
    print("Registered model versions:", sorted(version_numbers | {"2"}))
    print(f"Champion alias version: {champion_version}")
    print(f"Exported champion to {CHAMPION_MODEL_PATH}")


if __name__ == "__main__":
    main()
