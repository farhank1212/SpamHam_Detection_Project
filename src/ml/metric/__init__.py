from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src.constant.training_pipeline import POSITIVE_LABEL
from src.entity.artifact_entity import ClassificationMetricArtifact

_LABELS = [0, 1]  # 0 = ham, 1 = spam


def calculate_metric(model, x, y) -> ClassificationMetricArtifact:
    """Imbalance-aware metrics (spam is only ~21% of the data).

    f1_score / precision_score / recall_score : the SPAM class (label 1)
    macro_f1_score : ham-F1 and spam-F1 averaged with equal weight
    micro_f1_score : pooled F1 -- for two classes this equals accuracy exactly
    accuracy       : reported next to them to make that visible
    confusion_matrix : {"tn", "fp", "fn", "tp"}
    model: anything with .predict();  x: raw message texts;  y: 0/1 labels
    """
    yhat = model.predict(x)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=_LABELS).ravel()
    return ClassificationMetricArtifact(
        f1_score=float(f1_score(y, yhat, pos_label=POSITIVE_LABEL, zero_division=0)),
        precision_score=float(precision_score(y, yhat, pos_label=POSITIVE_LABEL, zero_division=0)),
        recall_score=float(recall_score(y, yhat, pos_label=POSITIVE_LABEL, zero_division=0)),
        macro_f1_score=float(f1_score(y, yhat, labels=_LABELS, average="macro", zero_division=0)),
        micro_f1_score=float(f1_score(y, yhat, labels=_LABELS, average="micro", zero_division=0)),
        accuracy=float(accuracy_score(y, yhat)),
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    )
