"""Pipeline-wide constants (one place to tune the project)."""
import os

from src.constant.database import COLLECTION_NAME
from src.constant.s3_bucket import TRAINING_BUCKET_NAME

# ---- columns / labels ---------------------------------------------------
TARGET_COLUMN = "Label"
FEATURE_COLUMN = "Message"
LABEL_MAPPING = {"ham": 0, "spam": 1}
POSITIVE_LABEL = 1  # "spam" is the positive class for precision / recall / F1
MIN_MESSAGE_CHARS = 2

# ---- directories / files ------------------------------------------------
ARTIFACT_DIR = "artifact"  # <project root>/artifact/<timestamp>/...
LOG_DIR = "logs"
LOG_FILE = "spamham.log"
FILE_NAME = "spamham.csv"
TRAIN_FILE_NAME = "train.csv"
TEST_FILE_NAME = "test.csv"
SCHEMA_FILE_PATH = os.path.join("config", "schema.yaml")

# New key on purpose: the old "model.pkl" in S3 pickles a different (wrapper)
# class and cannot be loaded by this code.
MODEL_FILE_NAME = "spamham_model_v2.pkl"

# ---- data ingestion -----------------------------------------------------
DATA_INGESTION_COLLECTION_NAME: str = COLLECTION_NAME
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TEST_SIZE: float = 0.2
# The train/test assignment of a message is a hash of (salt, message), so a
# message can never move between train and test when the dataset grows.
DATA_INGESTION_SPLIT_SALT: str = "spamham-v1"

# ---- data validation ----------------------------------------------------
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_REPORT_DIR: str = "report"
DATA_VALIDATION_REPORT_FILE_NAME: str = "report.json"
DATA_VALIDATION_MIN_TRAIN_ROWS: int = 500
DATA_VALIDATION_MAX_SPAM_RATE_SHIFT: float = 0.05   # |train - test| spam share
DATA_VALIDATION_MAX_MEDIAN_LENGTH_RATIO: float = 2.0  # drift warning bound

# ---- data transformation ------------------------------------------------
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"

# ---- model trainer ------------------------------------------------------
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_NAME: str = "model.pkl"
MODEL_TRAINER_REPORT_FILE_NAME: str = "training_report.json"
MODEL_TRAINER_CACHE_DIR: str = "cache"
MODEL_TRAINER_MODEL_CONFIG_FILE_PATH: str = os.path.join("config", "model.yaml")
# Minimum cross-validated F1 (spam class) the best model must reach.
# NOTE: "always predict ham" already scores ~79% accuracy on this data, so the
# floor is on F1 for the spam class, not on accuracy.
MODEL_TRAINER_EXPECTED_SCORE: float = 0.90

# ---- model evaluation / pushing -----------------------------------------
# New model replaces the S3 model only if F1(new) > F1(S3) + this margin.
MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE: float = 0.01
MODEL_PUSHER_BUCKET_NAME = TRAINING_BUCKET_NAME
