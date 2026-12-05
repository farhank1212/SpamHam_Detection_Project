import sys
from typing import Dict, Optional

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.data_validation import DataValidation
from src.components.model_evaluation import ModelEvaluation
from src.components.model_pusher import ModelPusher
from src.components.model_trainer import ModelTrainer
from src.entity.config_entity import (DataIngestionConfig,
                                      DataTransformationConfig,
                                      DataValidationConfig,
                                      ModelEvaluationConfig, ModelPusherConfig,
                                      ModelTrainerConfig,
                                      TrainingPipelineConfig)
from src.exception import SpamhamException
from src.logger import logging


class TrainPipeline:
    def __init__(self, pipeline_config: Optional[TrainingPipelineConfig] = None):
        # A fresh config (=fresh timestamped artifact folder) for EVERY run.
        self.pipeline_config = pipeline_config or TrainingPipelineConfig()
        self.data_ingestion_config = DataIngestionConfig(self.pipeline_config)
        self.data_validation_config = DataValidationConfig(self.pipeline_config)
        self.data_transformation_config = DataTransformationConfig(self.pipeline_config)
        self.model_trainer_config = ModelTrainerConfig(self.pipeline_config)
        self.model_evaluation_config = ModelEvaluationConfig()
        self.model_pusher_config = ModelPusherConfig()

    def run_pipeline(self) -> Dict:
        """Run all stages. Returns a summary dict (JSON friendly)."""
        logging.info("Entered run_pipeline (artifacts: %s)", self.pipeline_config.artifact_dir)
        try:
            ingestion = DataIngestion(self.data_ingestion_config).initiate_data_ingestion()

            validation = DataValidation(ingestion, self.data_validation_config).initiate_data_validation()
            if not validation.validation_status:  # STOP here instead of crashing later on None
                raise ValueError(f"Data validation failed ({validation.message}); see {validation.report_file_path}")

            transformation = DataTransformation(
                ingestion, validation, self.data_transformation_config
            ).initiate_data_transformation()

            trainer = ModelTrainer(transformation, self.model_trainer_config).initiate_model_trainer()

            evaluation = ModelEvaluation(self.model_evaluation_config, transformation, trainer).initiate_model_evaluation()

            pushed, storage = False, None
            if evaluation.is_model_accepted:
                # S3 is only written when this run could see what is in it (see dual_storage.py)
                allow_s3 = evaluation.s3_state != "unreachable"
                storage = ModelPusher(trainer, self.model_pusher_config).initiate_model_pusher(allow_s3=allow_s3).storage_report
                pushed = True
            else:
                logging.info("Model not accepted; the production model stays in place.")
                if evaluation.s3_state == "absent":  # S3 reachable but empty, a local model exists
                    seeding = ModelPusher(trainer, self.model_pusher_config).seed_s3_from_local()
                    storage = {"seeded_s3_from_local": seeding["seeded"], "s3_error": seeding["s3_error"]}

            summary = {
                "data_source": ingestion.data_source,  # "mongo" or "csv"
                "data_fallback_reason": ingestion.data_fallback_reason,  # None unless MongoDB failed
                "model": trainer.best_model_name,
                "cv_f1": trainer.cv_f1_score,
                "cv_macro_f1": trainer.cv_scores.get("f1_macro"),
                "test_f1": evaluation.trained_model_metric_artifact.f1_score,
                "test_precision": evaluation.trained_model_metric_artifact.precision_score,
                "test_recall": evaluation.trained_model_metric_artifact.recall_score,
                "test_macro_f1": evaluation.trained_model_metric_artifact.macro_f1_score,
                "test_micro_f1": evaluation.trained_model_metric_artifact.micro_f1_score,
                "test_accuracy": evaluation.trained_model_metric_artifact.accuracy,
                "test_confusion_matrix": evaluation.trained_model_metric_artifact.confusion_matrix,
                "production_f1": (None if evaluation.best_model_metric_artifact is None
                                  else evaluation.best_model_metric_artifact.f1_score),
                "f1_improvement": evaluation.f1_improvement,
                "accepted": evaluation.is_model_accepted,
                "pushed": pushed,
                "s3_state": evaluation.s3_state,  # what S3 looked like during the comparison
                "storage": storage,  # e.g. {"local": True, "s3": True, "s3_error": None}
                "artifact_dir": self.pipeline_config.artifact_dir,
            }
            logging.info("Training pipeline finished: %s", summary)
            return summary
        except Exception as e:
            raise SpamhamException(e, sys) from e
