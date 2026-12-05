import importlib
import os
import shutil
import sys
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.constant.training_pipeline import FEATURE_COLUMN, TARGET_COLUMN
from src.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from src.entity.config_entity import ModelTrainerConfig
from src.exception import SpamhamException
from src.logger import logging
from src.ml.dense import ToDense
from src.ml.metric import calculate_metric
from src.ml.text_preprocessing import clean_text
from src.utils.main_utils import MainUtils


def build_vectorizer(params: Dict) -> TfidfVectorizer:
    params = dict(params or {})
    if "ngram_range" in params:
        params["ngram_range"] = tuple(params["ngram_range"])  # YAML gives a list
    return TfidfVectorizer(preprocessor=clean_text, **params)


def cv_scores_of_best(search: GridSearchCV) -> Dict[str, float]:
    """Mean cross-validation score of every configured metric, for the winning parameters."""
    idx = search.best_index_
    return {
        key.replace("mean_test_", ""): float(values[idx])
        for key, values in search.cv_results_.items()
        if key.startswith("mean_test_")
    }


class ModelTrainer:
    """Grid-search every model in config/model.yaml and keep the best by CV F1 (spam).

    Each candidate is ONE sklearn Pipeline(tfidf -> classifier) fitted on sparse
    matrices. The pickled winner therefore carries its own cleaning + vocabulary:
    one object, nothing to keep in sync between training and the API.
    """

    def __init__(self, data_transformation_artifact: DataTransformationArtifact, model_trainer_config: ModelTrainerConfig):
        self.data_transformation_artifact = data_transformation_artifact
        self.config = model_trainer_config
        self.utils = MainUtils()

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        logging.info("Entered initiate_model_trainer")
        try:
            train_df = pd.read_csv(self.data_transformation_artifact.transformed_train_file_path, keep_default_na=False)
            test_df = pd.read_csv(self.data_transformation_artifact.transformed_test_file_path, keep_default_na=False)
            x_train, y_train = train_df[FEATURE_COLUMN], train_df[TARGET_COLUMN].to_numpy()
            x_test, y_test = test_df[FEATURE_COLUMN], test_df[TARGET_COLUMN].to_numpy()

            model_config = self.utils.read_yaml_file(self.config.model_config_file_path)
            grid_params = dict(model_config["grid_search"]["params"])

            selection_metric = grid_params.get("refit") or "f1"
            comparison, best_search, best_name = [], None, None
            os.makedirs(self.config.cache_dir, exist_ok=True)
            try:
                for key, model_def in model_config["model_selection"].items():
                    model_class = getattr(importlib.import_module(model_def["module"]), model_def["class"])
                    # memory=cache: the TF-IDF fit of each CV fold is computed once and
                    # reused by every parameter combination and every model.
                    # A model may override TF-IDF settings and ask for dense input (GaussianNB only).
                    vectorizer_params = {**(model_config.get("vectorizer") or {}), **(model_def.get("vectorizer") or {})}
                    steps = [("tfidf", build_vectorizer(vectorizer_params))]
                    if model_def.get("dense"):
                        steps.append(("dense", ToDense()))
                    steps.append(("clf", model_class()))
                    pipeline = Pipeline(steps, memory=self.config.cache_dir)
                    param_grid = {f"clf__{k}": v for k, v in model_def["search_param_grid"].items()}
                    logging.info("Grid search for %s", model_def["class"])
                    search = GridSearchCV(pipeline, param_grid, **grid_params)
                    search.fit(x_train, y_train)

                    scores = cv_scores_of_best(search)
                    comparison.append({
                        "model": model_def["class"],
                        "cv_f1": float(search.best_score_),
                        "cv_scores": scores,
                        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
                    })
                    logging.info("%s: CV scores of the best parameters = %s", model_def["class"],
                                 {k: round(v, 4) for k, v in scores.items()})
                    if best_search is None or search.best_score_ > best_search.best_score_:
                        best_search, best_name = search, model_def["class"]
            finally:
                shutil.rmtree(self.config.cache_dir, ignore_errors=True)

            if best_search.best_score_ < self.config.expected_score:
                raise Exception(
                    f"Best CV {selection_metric} {best_search.best_score_:.4f} is below the required {self.config.expected_score}"
                )

            final_model = best_search.best_estimator_  # already refitted on all training rows
            final_model.memory = None  # do not pickle the (deleted) cache path

            # Selection used cross-validation only; the test split is for reporting.
            metric = calculate_metric(final_model, x_test, y_test)
            logging.info("Held-out test metrics: %s", metric)

            self.utils.save_object(self.config.trained_model_file_path, final_model)
            artifact = ModelTrainerArtifact(
                trained_model_file_path=self.config.trained_model_file_path,
                metric_artifact=metric,
                best_model_name=best_name,
                best_params={k.replace("clf__", ""): v for k, v in best_search.best_params_.items()},
                cv_f1_score=float(best_search.best_score_),
                cv_scores=cv_scores_of_best(best_search),
                model_comparison=comparison,
            )
            self.utils.write_json_file(self.config.report_file_path, artifact.__dict__ | {"metric_artifact": metric.__dict__})
            return artifact
        except Exception as e:
            raise SpamhamException(e, sys) from e
