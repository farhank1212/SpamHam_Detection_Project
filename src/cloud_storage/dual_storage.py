"""STORAGE_BACKEND=both: keep the model in AWS S3 AND in a local folder.

* save  : local copy first (so a copy always exists), then S3. If S3 fails
          (expired free plan, bad credentials, no network) the run still succeeds
          and the result says so.
* read  : S3 first, local folder if S3 is unreachable or has no model.
* check : a "no production model yet" answer is only given when it is certain.
          If S3 is unreachable AND the local folder is empty the code stops with
          a clear message instead of guessing (guessing could overwrite a better
          model that exists in S3).

When your AWS free plan ends nothing needs to change in the code: the local copy
keeps serving. You may then set STORAGE_BACKEND=local to silence the S3 warnings.
"""
import os
from typing import Callable, Optional, Tuple

from src.cloud_storage.local_storage import LocalStorageService
from src.logger import logging


class DualStorageService:
    def __init__(self, s3_factory: Callable[[], object], local: Optional[LocalStorageService] = None):
        self._s3_factory = s3_factory  # called lazily; S3 problems must not break start-up
        self.local = local or LocalStorageService()

    def _get_s3(self) -> Tuple[Optional[object], Optional[Exception]]:
        try:
            return self._s3_factory(), None
        except Exception as e:  # missing / invalid credentials, expired account, ...
            logging.warning("S3 is unavailable (%s); using the local folder only.", e)
            return None, e

    # ------------------------------------------------------------------ check
    def s3_key_path_available(self, bucket_name=None, s3_key=None) -> bool:
        s3, s3_error = self._get_s3()
        if s3 is not None:
            try:
                if s3.s3_key_path_available(bucket_name=bucket_name, s3_key=s3_key):
                    return True
            except Exception as e:
                s3_error = e
                logging.warning("S3 check failed (%s); looking in the local folder.", e)
        if self.local.s3_key_path_available(s3_key=s3_key):
            return True
        if s3_error is not None:
            raise RuntimeError(
                f"S3 is unreachable ({type(s3_error).__name__}) and there is no local model, so I cannot tell "
                "whether a production model already exists. To train without AWS set STORAGE_BACKEND=local in .env."
            )
        return False  # S3 answered 'not there' and the local folder is empty -> first run

    # ------------------------------------------------------------------- read
    def load_model(self, model_name: str, bucket_name=None, model_dir=None):
        s3, _ = self._get_s3()
        if s3 is not None:
            try:
                if s3.s3_key_path_available(bucket_name=bucket_name, s3_key=model_name):
                    return s3.load_model(model_name, bucket_name=bucket_name)
            except Exception as e:
                logging.warning("Could not read the model from S3 (%s); using the local copy.", e)
        return self.local.load_model(model_name)

    # ------------------------------------------------------------------ write
    def upload_file(self, from_filename: str, to_filename: str, bucket_name=None, remove: bool = True) -> dict:
        report = {"local": False, "s3": False, "s3_error": None}
        self.local.upload_file(from_filename, to_filename, remove=False)  # raises if even this fails
        report["local"] = True
        try:
            s3, s3_error = self._get_s3()
            if s3 is None:
                raise RuntimeError(f"S3 client could not be created: {s3_error}")
            s3.upload_file(from_filename, to_filename, bucket_name=bucket_name, remove=False)
            report["s3"] = True
        except Exception as e:
            report["s3_error"] = str(e)[:300]
            logging.warning("Model saved locally, but the S3 upload failed: %s", e)
        if remove:
            os.remove(from_filename)
        return report
