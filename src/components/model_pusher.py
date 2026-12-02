import sys

from src.entity.artifact_entity import ModelPusherArtifact, ModelTrainerArtifact
from src.entity.config_entity import ModelPusherConfig
from src.exception import SpamhamException
from src.logger import logging
from src.ml.model.s3_estimator import SpamhamDetector


class ModelPusher:
    def __init__(self, model_trainer_artifact: ModelTrainerArtifact, model_pusher_config: ModelPusherConfig):
        self.model_trainer_artifact = model_trainer_artifact
        self.config = model_pusher_config
        self.detector = SpamhamDetector(bucket_name=self.config.bucket_name, model_path=self.config.s3_model_key_path)

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        logging.info("Saving model (key %s, bucket %s)", self.config.s3_model_key_path, self.config.bucket_name)
        try:
            report = self.detector.save_model(from_file=self.model_trainer_artifact.trained_model_file_path)
            if report.get("s3") is False:
                logging.warning("Model is NOT in S3 (%s); the local copy is in use.", report.get("s3_error"))
            return ModelPusherArtifact(
                bucket_name=self.config.bucket_name,
                s3_model_path=self.config.s3_model_key_path,
                storage_report=report,
            )
        except Exception as e:
            raise SpamhamException(e, sys) from e
