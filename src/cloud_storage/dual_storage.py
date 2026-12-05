"""STORAGE_BACKEND=both (default): AWS S3 is the main store, a local folder is the fallback.

* read  : S3 first; the local copy only if S3 is unreachable or has no model.
* save  : local copy first (so a copy always exists), then S3.
* safety: S3 is written only when the run could actually SEE what is in S3.
          If S3 could not be checked while the new model was compared with the
          production model, S3 may hold a better model, so the upload is skipped
          and only the local copy is updated. Nothing is ever overwritten blindly.

When S3 works again, the next run compares against the S3 model as usual and
publishes to S3 if the new model is better.
"""
import os
from typing import Callable, Optional, Tuple

from src.cloud_storage.local_storage import LocalStorageService
from src.logger import logging


class DualStorageService:
    def __init__(self, s3_factory: Callable[[], object], local: Optional[LocalStorageService] = None):
        self._s3_factory = s3_factory  # called lazily; S3 problems must not break start-up
        self.local = local or LocalStorageService()
        # What the last existence check saw in S3: "present" | "absent" | "unreachable"
        self.last_s3_status = "unknown"

    def _get_s3(self) -> Tuple[Optional[object], Optional[Exception]]:
        try:
            return self._s3_factory(), None
        except Exception as e:  # missing / invalid credentials, expired account, ...
            logging.warning("S3 is unavailable (%s); using the local folder only.", e)
            return None, e

    # ------------------------------------------------------------------ check
    def s3_key_path_available(self, bucket_name=None, s3_key=None) -> bool:
        """True if a model exists in S3 or, failing that, in the local folder."""
        s3, _ = self._get_s3()
        self.last_s3_status = "unreachable" if s3 is None else "absent"
        if s3 is not None:
            try:
                if s3.s3_key_path_available(bucket_name=bucket_name, s3_key=s3_key):
                    self.last_s3_status = "present"
                    return True
            except Exception as e:
                self.last_s3_status = "unreachable"
                logging.warning("S3 check failed (%s); falling back to the local folder.", e)
        if self.local.s3_key_path_available(s3_key=s3_key):
            return True
        if self.last_s3_status == "unreachable":
            logging.warning("S3 is unreachable and no local model exists: this run will use the local folder only.")
        return False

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

    # ------------------------------------------------------------------- seed
    def seed_s3_from_local(self, model_name: str, bucket_name=None) -> dict:
        """S3 is reachable but empty while a local model exists (for example it was trained
        before AWS was set up): copy the local production model up, so S3 becomes the main store."""
        report = {"seeded": False, "s3_error": None}
        path = self.local._path(model_name)
        if not path.is_file():
            return report
        try:
            s3, s3_error = self._get_s3()
            if s3 is None:
                raise RuntimeError(f"S3 client could not be created: {s3_error}")
            if s3.s3_key_path_available(bucket_name=bucket_name, s3_key=model_name):
                return report  # something appeared in S3 in the meantime: never overwrite it
            s3.upload_file(str(path), model_name, bucket_name=bucket_name, remove=False)
            report["seeded"] = True
            logging.info("S3 was empty: copied the local production model to S3.")
        except Exception as e:
            report["s3_error"] = str(e)[:300]
            logging.warning("Could not copy the local model to S3: %s", e)
        return report

    # ------------------------------------------------------------------ write
    def upload_file(self, from_filename: str, to_filename: str, bucket_name=None,
                    remove: bool = True, allow_s3: bool = True) -> dict:
        report = {"local": False, "s3": False, "s3_error": None}
        self.local.upload_file(from_filename, to_filename, remove=False)  # raises if even this fails
        report["local"] = True
        if not allow_s3:
            report["s3_error"] = ("S3 could not be checked while the new model was compared with the production "
                                  "model, so S3 was left untouched (it may hold a better model).")
            logging.warning("Model saved locally only. %s", report["s3_error"])
        else:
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
