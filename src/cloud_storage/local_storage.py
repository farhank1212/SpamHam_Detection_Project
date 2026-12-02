"""Keep the trained model in a local folder instead of S3 (STORAGE_BACKEND=local).

Offers the same three methods SpamhamDetector uses from SimpleStorageService,
so training, evaluation and the API work unchanged.
"""
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from src.constant.env_variable import LOCAL_MODEL_DIR_ENV_KEY
from src.logger import logging

DEFAULT_LOCAL_MODEL_DIR = "model_store"


class LocalStorageService:
    def __init__(self, root: Optional[str] = None):
        self.root = Path(root or os.getenv(LOCAL_MODEL_DIR_ENV_KEY) or DEFAULT_LOCAL_MODEL_DIR).resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:  # blocks "../x" and absolute paths
            raise ValueError(f"Unsafe model key: {key!r}")
        return path

    def s3_key_path_available(self, bucket_name=None, s3_key=None) -> bool:
        return self._path(s3_key).is_file()

    def load_model(self, model_name: str, bucket_name=None, model_dir=None):
        path = self._path(model_name)
        if not path.is_file():
            raise FileNotFoundError(f"No model found at {path}. Train first (POST /train).")
        logging.info("Loading model from %s", path)
        with open(path, "rb") as fh:
            return pickle.load(fh)

    def upload_file(self, from_filename: str, to_filename: str, bucket_name=None, remove: bool = True) -> None:
        target = self._path(to_filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Copy to a temp file, then replace atomically: the running API never
        # sees a half-written model.
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        os.close(fd)
        try:
            shutil.copyfile(from_filename, tmp)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        logging.info("Saved model to %s", target)
        if remove:
            os.remove(from_filename)
