import joblib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.preprocessing.prepare import build_preprocessor
from src.utils.config import RESULTS_DIR, MODELS_DIR, RANDOM_STATE


def build_pipeline(model, X: pd.DataFrame) -> Pipeline:
    preprocessor = build_preprocessor(X)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def train_baseline(model, X_train, y_train) -> Pipeline:
    pipeline = build_pipeline(model, X_train)
    pipeline.fit(X_train, y_train)
    return pipeline


def tune_model(model, X_train, y_train, param_grid: Dict) -> Tuple[Pipeline, Dict]:
    pipeline = build_pipeline(model, X_train)
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_params_


def save_model(model, name: str, directory: Path = MODELS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(model, path)
    return path


def save_metadata(metadata: dict, name: str, directory: Path = MODELS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / f"{name}.metadata.json"
    metadata = dict(metadata)
    metadata["saved_at"] = datetime.utcnow().isoformat() + "Z"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return metadata_path
