from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DataIngestionArtifact:
    trained_file_path: str
    test_file_path: str
    data_source: str = "mongo"  # "mongo" or "csv" (what this run really read)
    data_fallback_reason: Optional[str] = None  # why MongoDB was not used, if the CSV fallback kicked in


@dataclass
class DataValidationArtifact:
    validation_status: bool
    message: str
    report_file_path: str


@dataclass
class DataTransformationArtifact:
    transformed_train_file_path: str
    transformed_test_file_path: str


@dataclass
class ClassificationMetricArtifact:
    """f1_score / precision_score / recall_score are for the SPAM class (label 1).

    macro_f1_score  = mean of ham-F1 and spam-F1 (both classes count equally).
    micro_f1_score  = F1 over all predictions pooled; for single-label problems
                      like this one it is mathematically EQUAL to accuracy, so it
                      shares accuracy's weakness on imbalanced data.
    """
    f1_score: float
    precision_score: float
    recall_score: float
    macro_f1_score: float
    micro_f1_score: float
    accuracy: float
    confusion_matrix: Dict[str, int] = field(default_factory=dict)  # tn, fp, fn, tp


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    metric_artifact: ClassificationMetricArtifact  # measured on the held-out test split
    best_model_name: str
    best_params: Dict
    cv_f1_score: float
    cv_scores: Dict[str, float] = field(default_factory=dict)  # CV means of the winner: f1, f1_macro, f1_micro, accuracy
    model_comparison: List[Dict] = field(default_factory=list)


@dataclass
class ModelEvaluationArtifact:
    is_model_accepted: bool
    f1_improvement: float  # trained F1 - S3 F1 (S3 F1 counts as 0 when no model exists)
    trained_model_path: str
    trained_model_metric_artifact: ClassificationMetricArtifact
    best_model_metric_artifact: Optional[ClassificationMetricArtifact]
    s3_state: str = "not_used"  # present | absent | unreachable | not_used (what S3 looked like during the comparison)


@dataclass
class ModelPusherArtifact:
    bucket_name: str
    s3_model_path: str
    storage_report: Dict = field(default_factory=dict)  # e.g. {"local": True, "s3": False, "s3_error": "..."}
