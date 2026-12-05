import sys
from typing import Optional

import pandas as pd

from src.constant.training_pipeline import FEATURE_COLUMN, TARGET_COLUMN
from src.entity.artifact_entity import (DataTransformationArtifact,
                                        ModelEvaluationArtifact,
                                        ModelTrainerArtifact)
from src.entity.config_entity import ModelEvaluationConfig
from src.exception import SpamhamException
from src.logger import logging
from src.ml.metric import calculate_metric
from src.ml.model.s3_estimator import SpamhamDetector
from src.utils.main_utils import MainUtils


class ModelEvaluation:
    """Accept the new model only if it beats the production model in S3 by a margin.

    Both models are scored on the SAME test split with spam-class F1.
    """

    def __init__(self, model_eval_config: ModelEvaluationConfig,
                 data_transformation_artifact: DataTransformationArtifact,
                 model_trainer_artifact: ModelTrainerArtifact):
        self.config = model_eval_config
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_artifact = model_trainer_artifact
        self.utils = MainUtils()
        self.s3_state = "not_used"

    def get_best_model(self) -> Optional[SpamhamDetector]:
        detector = SpamhamDetector(bucket_name=self.config.bucket_name, model_path=self.config.s3_model_key_path)
        # s3 mode: real S3 errors raise.  both mode: S3 first, local fallback, S3 state is recorded.
        present = detector.is_model_present()
        self.s3_state = detector.s3_status
        return detector if present else None

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        logging.info("Entered initiate_model_evaluation")
        try:
            test_df = pd.read_csv(self.data_transformation_artifact.transformed_test_file_path, keep_default_na=False)
            x_test, y_test = test_df[FEATURE_COLUMN], test_df[TARGET_COLUMN].to_numpy()

            trained_model = self.utils.load_object(self.model_trainer_artifact.trained_model_file_path)
            trained_metric = calculate_metric(trained_model, x_test, y_test)

            best_model = self.get_best_model()
            best_metric = calculate_metric(best_model, x_test, y_test) if best_model is not None else None

            baseline_f1 = 0.0 if best_metric is None else best_metric.f1_score
            improvement = trained_metric.f1_score - baseline_f1
            # No production model yet -> accept (the trainer already enforced a minimum CV F1).
            accepted = best_metric is None or improvement > self.config.changed_threshold_score

            logging.info("Evaluation - new model metrics: %s", trained_metric)
            logging.info("Evaluation - production model metrics: %s", best_metric)
            logging.info(
                "Evaluation: new spam-F1=%.4f (macro %.4f, micro %.4f, accuracy %.4f), production spam-F1=%s, "
                "improvement=%.4f, margin=%.4f -> accepted=%s",
                trained_metric.f1_score, trained_metric.macro_f1_score, trained_metric.micro_f1_score,
                trained_metric.accuracy,
                "none" if best_metric is None else f"{best_metric.f1_score:.4f}",
                improvement, self.config.changed_threshold_score, accepted,
            )
            return ModelEvaluationArtifact(
                is_model_accepted=bool(accepted),
                f1_improvement=float(improvement),
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
                trained_model_metric_artifact=trained_metric,
                best_model_metric_artifact=best_metric,
                s3_state=self.s3_state,
            )
        except Exception as e:
            raise SpamhamException(e, sys) from e
