import hashlib
import os
import sys
from typing import Tuple

import pandas as pd

from src.constant.env_variable import CSV_DATA_PATH_ENV_KEY, DATA_SOURCE_ENV_KEY
from src.constant.training_pipeline import (FEATURE_COLUMN, LABEL_MAPPING,
                                            MIN_MESSAGE_CHARS, TARGET_COLUMN)
from src.data_access.spamham_data import SpamhamData
from src.entity.artifact_entity import DataIngestionArtifact
from src.entity.config_entity import DataIngestionConfig
from src.exception import SpamhamException
from src.logger import logging


DEFAULT_CSV_DATA_PATH = os.path.join("notebooks", "spamham.csv")


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        self.config = data_ingestion_config
        self.data_source = "mongo"  # set by load_raw_dataframe()
        self.data_fallback_reason = None

    # ------------------------------------------------------------ cleaning
    @staticmethod
    def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Keep the two needed columns, normalise labels, drop bad / duplicate rows."""
        missing = {FEATURE_COLUMN, TARGET_COLUMN} - set(df.columns)
        if missing:
            raise ValueError(f"Collection is missing required columns: {sorted(missing)} (got {list(df.columns)})")

        n_start = len(df)
        df = df[[FEATURE_COLUMN, TARGET_COLUMN]].dropna()
        df[FEATURE_COLUMN] = df[FEATURE_COLUMN].astype(str).str.strip()
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
        df = df[df[FEATURE_COLUMN].str.len() >= MIN_MESSAGE_CHARS]
        df = df[df[TARGET_COLUMN].isin(LABEL_MAPPING)]

        # The same text with two different labels is ambiguous: drop it entirely.
        label_count = df.groupby(FEATURE_COLUMN)[TARGET_COLUMN].transform("nunique")
        n_conflict = int((label_count > 1).sum())
        df = df[label_count == 1]
        df = df.drop_duplicates(subset=[FEATURE_COLUMN]).reset_index(drop=True)

        logging.info(
            "Cleaning: %d rows in, %d rows kept (%d had conflicting labels)", n_start, len(df), n_conflict
        )
        return df

    # --------------------------------------------------------------- split
    @staticmethod
    def _bucket(text: str, salt: str) -> int:
        digest = hashlib.sha1(f"{salt}|{text}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % 10_000

    def split_data_as_train_test(self, dataframe: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Deterministic split: a message always lands on the same side, run after run.

        That keeps the test set stable when the collection grows, so the S3 model
        (trained earlier) has never seen the rows the new model is compared on.
        """
        threshold = int(self.config.test_size * 10_000)
        is_test = dataframe[FEATURE_COLUMN].map(lambda t: self._bucket(t, self.config.split_salt) < threshold)
        train_set, test_set = dataframe[~is_test], dataframe[is_test]
        if train_set.empty or test_set.empty:
            raise ValueError(f"Split produced an empty set (train={len(train_set)}, test={len(test_set)})")

        os.makedirs(self.config.ingested_data_dir, exist_ok=True)
        train_set.to_csv(self.config.training_file_path, index=False, header=True)
        test_set.to_csv(self.config.testing_file_path, index=False, header=True)
        logging.info(
            "Split: train=%d (spam %.1f%%), test=%d (spam %.1f%%)",
            len(train_set), 100 * (train_set[TARGET_COLUMN] == "spam").mean(),
            len(test_set), 100 * (test_set[TARGET_COLUMN] == "spam").mean(),
        )
        return train_set, test_set

    # ---------------------------------------------------------- feature store
    # ----------------------------------------------------------- data source
    def _read_mongo(self) -> pd.DataFrame:
        logging.info("Exporting data from MongoDB collection %s", self.config.collection_name)
        return SpamhamData().export_collection_as_dataframe(collection_name=self.config.collection_name)

    @staticmethod
    def _read_csv() -> pd.DataFrame:
        path = os.getenv(CSV_DATA_PATH_ENV_KEY) or DEFAULT_CSV_DATA_PATH
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CSV data file not found: {path}. Set {CSV_DATA_PATH_ENV_KEY} in .env.")
        logging.info("Reading data from CSV file %s", path)
        return pd.read_csv(path, keep_default_na=False)  # keep texts like "NA" / "null" as text

    def load_raw_dataframe(self) -> pd.DataFrame:
        """DATA_SOURCE = auto (default) | mongo | csv.

        auto  -> MongoDB first; only if it cannot be reached, fall back to the CSV
                 (logged as a warning and reported in the result as data_fallback_reason)
        mongo -> MongoDB only; any error stops the run
        csv   -> the CSV file only, MongoDB is never contacted
        """
        source = (os.getenv(DATA_SOURCE_ENV_KEY) or "auto").strip().lower()
        if source == "csv":
            self.data_source = "csv"
            return self._read_csv()
        if source == "mongo":
            self.data_source = "mongo"
            return self._read_mongo()
        if source == "auto":
            try:
                self.data_source = "mongo"
                return self._read_mongo()
            except Exception as e:
                self.data_fallback_reason = f"MongoDB unavailable: {str(e)[:200]}"
                logging.warning("%s; falling back to the CSV file.", self.data_fallback_reason)
                self.data_source = "csv"
                return self._read_csv()
        raise ValueError(f"{DATA_SOURCE_ENV_KEY} must be 'mongo', 'csv' or 'auto', got {source!r}")

    def export_data_into_feature_store(self) -> pd.DataFrame:
        try:
            dataframe = self.load_raw_dataframe()
            if dataframe.empty:
                raise ValueError(f"The {self.data_source} data source returned no rows.")
            logging.info("Exported dataframe shape: %s", dataframe.shape)
            os.makedirs(os.path.dirname(self.config.feature_store_file_path), exist_ok=True)
            dataframe.to_csv(self.config.feature_store_file_path, index=False, header=True)
            return dataframe
        except Exception as e:
            raise SpamhamException(e, sys) from e

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        logging.info("Entered initiate_data_ingestion")
        try:
            dataframe = self.clean_dataframe(self.export_data_into_feature_store())
            self.split_data_as_train_test(dataframe)
            artifact = DataIngestionArtifact(
                trained_file_path=self.config.training_file_path,
                test_file_path=self.config.testing_file_path,
                data_source=self.data_source,
                data_fallback_reason=self.data_fallback_reason,
            )
            logging.info("Data ingestion artifact: %s", artifact)
            return artifact
        except Exception as e:
            raise SpamhamException(e, sys) from e
