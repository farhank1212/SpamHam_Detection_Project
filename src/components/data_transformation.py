import os
import sys

import pandas as pd

from src.constant.training_pipeline import FEATURE_COLUMN, LABEL_MAPPING, TARGET_COLUMN
from src.entity.artifact_entity import (DataIngestionArtifact,
                                        DataTransformationArtifact,
                                        DataValidationArtifact)
from src.entity.config_entity import DataTransformationConfig
from src.exception import SpamhamException
from src.logger import logging


class DataTransformation:
    """Encode labels (ham=0, spam=1) and write the model-ready train/test files.

    TF-IDF is deliberately NOT fitted here any more. It lives inside the model
    pipeline (see model_trainer.py), so (a) it is re-fitted inside each
    cross-validation fold - no vocabulary leaks from validation folds - and
    (b) the cleaning + vectorising used in production is, by construction,
    identical to what was trained.
    """

    def __init__(self, data_ingestion_artifact: DataIngestionArtifact,
                 data_validation_artifact: DataValidationArtifact,
                 data_transformation_config: DataTransformationConfig):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_artifact = data_validation_artifact
        self.config = data_transformation_config

    @staticmethod
    def encode(df: pd.DataFrame) -> pd.DataFrame:
        out = df[[FEATURE_COLUMN, TARGET_COLUMN]].copy()
        out[TARGET_COLUMN] = out[TARGET_COLUMN].map(LABEL_MAPPING)
        if out[TARGET_COLUMN].isna().any():
            raise ValueError("Found labels outside %s" % list(LABEL_MAPPING))
        out[TARGET_COLUMN] = out[TARGET_COLUMN].astype(int)
        return out

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        logging.info("Entered initiate_data_transformation")
        try:
            if not self.data_validation_artifact.validation_status:
                raise ValueError(f"Refusing to transform invalid data: {self.data_validation_artifact.message}")

            train_df = self.encode(pd.read_csv(self.data_ingestion_artifact.trained_file_path, keep_default_na=False))
            test_df = self.encode(pd.read_csv(self.data_ingestion_artifact.test_file_path, keep_default_na=False))

            os.makedirs(os.path.dirname(self.config.transformed_train_file_path), exist_ok=True)
            train_df.to_csv(self.config.transformed_train_file_path, index=False)
            test_df.to_csv(self.config.transformed_test_file_path, index=False)

            artifact = DataTransformationArtifact(
                transformed_train_file_path=self.config.transformed_train_file_path,
                transformed_test_file_path=self.config.transformed_test_file_path,
            )
            logging.info("Data transformation artifact: %s", artifact)
            return artifact
        except Exception as e:
            raise SpamhamException(e, sys) from e
