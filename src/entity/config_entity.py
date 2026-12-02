import os
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from src.constant import prediction_pipeline as pred
from src.constant import training_pipeline as tp


class TrainingPipelineConfig:
    """Created once PER RUN, so every run gets its own timestamped artifact folder."""

    def __init__(self, artifact_root: str = tp.ARTIFACT_DIR, timestamp: Optional[str] = None):
        self.timestamp = timestamp or datetime.now().strftime("%m_%d_%Y_%H_%M_%S")
        self.artifact_dir = os.path.join(artifact_root, self.timestamp)


class DataIngestionConfig:
    def __init__(self, cfg: TrainingPipelineConfig):
        self.data_ingestion_dir = os.path.join(cfg.artifact_dir, tp.DATA_INGESTION_DIR_NAME)
        self.feature_store_file_path = os.path.join(
            self.data_ingestion_dir, tp.DATA_INGESTION_FEATURE_STORE_DIR, tp.FILE_NAME
        )
        self.ingested_data_dir = os.path.join(self.data_ingestion_dir, tp.DATA_INGESTION_INGESTED_DIR)
        self.training_file_path = os.path.join(self.ingested_data_dir, tp.TRAIN_FILE_NAME)
        self.testing_file_path = os.path.join(self.ingested_data_dir, tp.TEST_FILE_NAME)
        self.test_size = tp.DATA_INGESTION_TEST_SIZE
        self.split_salt = tp.DATA_INGESTION_SPLIT_SALT
        self.collection_name = tp.DATA_INGESTION_COLLECTION_NAME


class DataValidationConfig:
    def __init__(self, cfg: TrainingPipelineConfig):
        self.data_validation_dir = os.path.join(cfg.artifact_dir, tp.DATA_VALIDATION_DIR_NAME)
        self.report_file_path = os.path.join(
            self.data_validation_dir, tp.DATA_VALIDATION_REPORT_DIR, tp.DATA_VALIDATION_REPORT_FILE_NAME
        )


class DataTransformationConfig:
    def __init__(self, cfg: TrainingPipelineConfig):
        self.data_transformation_dir = os.path.join(cfg.artifact_dir, tp.DATA_TRANSFORMATION_DIR_NAME)
        data_dir = os.path.join(self.data_transformation_dir, tp.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR)
        self.transformed_train_file_path = os.path.join(data_dir, tp.TRAIN_FILE_NAME)
        self.transformed_test_file_path = os.path.join(data_dir, tp.TEST_FILE_NAME)


class ModelTrainerConfig:
    def __init__(self, cfg: TrainingPipelineConfig):
        self.model_trainer_dir = os.path.join(cfg.artifact_dir, tp.MODEL_TRAINER_DIR_NAME)
        self.trained_model_file_path = os.path.join(
            self.model_trainer_dir, tp.MODEL_TRAINER_TRAINED_MODEL_DIR, tp.MODEL_TRAINER_TRAINED_MODEL_NAME
        )
        self.report_file_path = os.path.join(self.model_trainer_dir, tp.MODEL_TRAINER_REPORT_FILE_NAME)
        self.cache_dir = os.path.join(self.model_trainer_dir, tp.MODEL_TRAINER_CACHE_DIR)
        self.expected_score = tp.MODEL_TRAINER_EXPECTED_SCORE
        self.model_config_file_path = tp.MODEL_TRAINER_MODEL_CONFIG_FILE_PATH


@dataclass
class ModelEvaluationConfig:
    changed_threshold_score: float = tp.MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE
    bucket_name: str = tp.MODEL_PUSHER_BUCKET_NAME
    s3_model_key_path: str = tp.MODEL_FILE_NAME


@dataclass
class ModelPusherConfig:
    bucket_name: str = tp.MODEL_PUSHER_BUCKET_NAME
    s3_model_key_path: str = tp.MODEL_FILE_NAME


@dataclass
class PredictionPipelineConfig:
    model_bucket_name: str = pred.MODEL_BUCKET_NAME
    model_file_name: str = tp.MODEL_FILE_NAME
