import sys
import threading
from typing import List

from src.entity.config_entity import PredictionPipelineConfig
from src.exception import SpamhamException
from src.logger import logging
from src.ml.model.s3_estimator import SpamhamDetector

# One detector for the whole process -> the model is downloaded ONCE, not on every request.
_detector = None
_lock = threading.Lock()


def _get_detector() -> SpamhamDetector:
    global _detector
    with _lock:
        if _detector is None:
            config = PredictionPipelineConfig()
            _detector = SpamhamDetector(bucket_name=config.model_bucket_name, model_path=config.model_file_name)
        return _detector


class PredictionPipeline:
    def run_pipeline(self, input_data: List[str]):
        """input_data: list of raw messages. Returns array of 0 (ham) / 1 (spam)."""
        try:
            texts = [t if isinstance(t, str) else "" for t in input_data]
            if not any(t.strip() for t in texts):
                raise ValueError("No text to classify.")
            return _get_detector().predict(texts)
        except Exception as e:
            raise SpamhamException(e, sys) from e

    @staticmethod
    def preload() -> None:
        """Download + unpickle the model now (called at app start-up)."""
        detector = _get_detector()
        with detector._lock:
            if detector.loaded_model is None:
                detector.loaded_model = detector.load_model()
        logging.info("Prediction model is loaded and cached.")

    @staticmethod
    def refresh() -> None:
        """Forget the cached model (call after a new model was pushed)."""
        global _detector
        with _lock:
            _detector = None
        logging.info("Cached prediction model dropped; it reloads on the next request.")
