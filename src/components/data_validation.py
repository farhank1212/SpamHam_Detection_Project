import sys

import pandas as pd

from src.constant.training_pipeline import (
    DATA_VALIDATION_MAX_MEDIAN_LENGTH_RATIO, DATA_VALIDATION_MAX_SPAM_RATE_SHIFT,
    DATA_VALIDATION_MIN_TRAIN_ROWS, FEATURE_COLUMN, TARGET_COLUMN)
from src.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from src.entity.config_entity import DataValidationConfig
from src.exception import SpamhamException
from src.logger import logging
from src.utils.main_utils import MainUtils


class DataValidation:
    """Schema / quality checks (hard failures) plus a light distribution check (warnings).

    The distribution check compares train vs test on spam share and median
    message length. It is NOT a full statistical drift test (the old code
    imported `evidently` but never called it).
    """

    def __init__(self, data_ingestion_artifact: DataIngestionArtifact, data_validation_config: DataValidationConfig):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.config = data_validation_config
        self.utils = MainUtils()
        self.schema = self.utils.read_schema_config_file()

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path, keep_default_na=False, na_values=[""])
        except Exception as e:
            raise SpamhamException(e, sys)

    def _columns_ok(self, df: pd.DataFrame) -> bool:
        return set(df.columns) == set(self.schema["columns"])

    def initiate_data_validation(self) -> DataValidationArtifact:
        logging.info("Entered initiate_data_validation")
        try:
            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)
            allowed = set(self.schema["allowed_labels"])

            checks = {
                "train_columns_match_schema": self._columns_ok(train_df),
                "test_columns_match_schema": self._columns_ok(test_df),
            }
            stats, drift = {}, {}

            if all(checks.values()):
                checks.update({
                    "no_missing_values": bool(not train_df.isna().any().any() and not test_df.isna().any().any()),
                    "labels_allowed": bool(set(train_df[TARGET_COLUMN]) <= allowed and set(test_df[TARGET_COLUMN]) <= allowed),
                    "enough_training_rows": len(train_df) >= DATA_VALIDATION_MIN_TRAIN_ROWS,
                    "both_classes_in_train": set(train_df[TARGET_COLUMN]) == allowed,
                    "both_classes_in_test": set(test_df[TARGET_COLUMN]) == allowed,
                })
                overlap = len(set(train_df[FEATURE_COLUMN]) & set(test_df[FEATURE_COLUMN]))
                checks["no_train_test_overlap"] = overlap == 0

                train_spam = float((train_df[TARGET_COLUMN] == "spam").mean())
                test_spam = float((test_df[TARGET_COLUMN] == "spam").mean())
                train_len = float(train_df[FEATURE_COLUMN].astype(str).str.len().median())
                test_len = float(test_df[FEATURE_COLUMN].astype(str).str.len().median())
                length_ratio = max(train_len, test_len) / max(min(train_len, test_len), 1.0)
                stats = {
                    "train_rows": len(train_df), "test_rows": len(test_df),
                    "train_spam_rate": train_spam, "test_spam_rate": test_spam,
                    "train_median_chars": train_len, "test_median_chars": test_len,
                    "train_test_overlap_messages": overlap,
                }
                drift = {
                    "spam_rate_shift": abs(train_spam - test_spam),
                    "median_length_ratio": length_ratio,
                    "drift_detected": bool(
                        abs(train_spam - test_spam) > DATA_VALIDATION_MAX_SPAM_RATE_SHIFT
                        or length_ratio > DATA_VALIDATION_MAX_MEDIAN_LENGTH_RATIO
                    ),
                }
                if drift["drift_detected"]:
                    logging.warning("Train/test distributions differ: %s", drift)

            failed = [name for name, ok in checks.items() if not ok]
            status = not failed
            message = "ok" if status else "failed checks: " + ", ".join(failed)
            self.utils.write_json_file(
                self.config.report_file_path,
                {"validation_status": status, "message": message, "checks": checks, "stats": stats, "drift": drift},
            )
            logging.info("Data validation: %s", message)
            return DataValidationArtifact(
                validation_status=status, message=message, report_file_path=self.config.report_file_path
            )
        except Exception as e:
            raise SpamhamException(e, sys) from e
