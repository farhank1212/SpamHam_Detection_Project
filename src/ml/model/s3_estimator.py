import os
import sys
import threading
from typing import Optional

from src.cloud_storage.aws_storage import SimpleStorageService
from src.cloud_storage.dual_storage import DualStorageService
from src.cloud_storage.local_storage import LocalStorageService
from src.constant.env_variable import STORAGE_BACKEND_ENV_KEY
from src.exception import SpamhamException
from src.logger import logging


def make_storage():
    """STORAGE_BACKEND = both (default) | s3 | local

    both  -> AWS S3 and a local folder; falls back to the folder if S3 is unavailable
    s3    -> AWS S3 only
    local -> local folder only (no AWS at all)
    """
    backend = (os.getenv(STORAGE_BACKEND_ENV_KEY) or "both").strip().lower()
    if backend == "both":
        # lambda: the class is looked up when called, so S3 problems surface lazily
        return DualStorageService(s3_factory=lambda: SimpleStorageService(), local=LocalStorageService())
    if backend == "s3":
        return SimpleStorageService()
    if backend == "local":
        return LocalStorageService()
    raise ValueError(f"{STORAGE_BACKEND_ENV_KEY} must be 'both', 's3' or 'local', got {backend!r}")


class SpamhamDetector:
    """Save / load the trained sklearn Pipeline (S3, local folder, or both) and predict with it.

    The model is downloaded ONCE and cached on the instance.
    """

    def __init__(self, bucket_name: str, model_path: str):
        self.bucket_name = bucket_name
        self.s3 = make_storage()
        self.model_path = model_path
        self.loaded_model = None
        self._lock = threading.Lock()

    def is_model_present(self, model_path: Optional[str] = None) -> bool:
        """Is there a model to compare against?

        s3    : S3 errors propagate (strict: a failed check never means "no model").
        local : the local folder.
        both  : S3 first, then the local folder; if S3 cannot be checked, see `s3_status`.
        """
        return self.s3.s3_key_path_available(bucket_name=self.bucket_name, s3_key=model_path or self.model_path)

    @property
    def s3_status(self) -> str:
        """'present' | 'absent' | 'unreachable' (both-mode, after is_model_present) or 'not_used'."""
        return getattr(self.s3, "last_s3_status", "not_used")

    def load_model(self):
        logging.info("Loading model %s from bucket %s", self.model_path, self.bucket_name)
        return self.s3.load_model(self.model_path, bucket_name=self.bucket_name)

    def save_model(self, from_file: str, remove: bool = False, allow_s3: bool = True) -> dict:
        """Returns a small report, e.g. {"local": True, "s3": False, "s3_error": "..."}.

        allow_s3=False (both-mode only) saves locally and leaves S3 untouched.
        """
        try:
            extra = {"allow_s3": False} if (not allow_s3 and isinstance(self.s3, DualStorageService)) else {}
            report = self.s3.upload_file(from_file, to_filename=self.model_path, bucket_name=self.bucket_name,
                                         remove=remove, **extra)
            return report if isinstance(report, dict) else {"saved": True}
        except Exception as e:
            raise SpamhamException(e, sys) from e  # was: raise (e, sys)  -> TypeError

    def seed_s3_from_local(self) -> dict:
        """both-mode only: publish the local model to an EMPTY S3. Otherwise a no-op."""
        if isinstance(self.s3, DualStorageService):
            return self.s3.seed_s3_from_local(self.model_path, self.bucket_name)
        return {"seeded": False, "s3_error": None}

    def predict(self, texts):
        """texts: list / Series of raw messages -> array of 0 (ham) / 1 (spam)."""
        try:
            with self._lock:
                if self.loaded_model is None:
                    self.loaded_model = self.load_model()
                model = self.loaded_model
            return model.predict(texts)
        except Exception as e:
            raise SpamhamException(e, sys) from e
