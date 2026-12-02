import json
import os
import pickle
import sys

import numpy as np
import yaml

from src.constant.training_pipeline import SCHEMA_FILE_PATH
from src.exception import SpamhamException
from src.logger import logging


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


class MainUtils:
    @staticmethod
    def read_yaml_file(filename: str) -> dict:
        try:
            with open(filename, "rb") as yaml_file:
                return yaml.safe_load(yaml_file)
        except Exception as e:
            raise SpamhamException(e, sys) from e

    def read_schema_config_file(self) -> dict:
        return self.read_yaml_file(SCHEMA_FILE_PATH)

    @staticmethod
    def write_json_file(file_path: str, content: dict) -> None:
        try:
            os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as fp:
                json.dump(content, fp, indent=2, default=_json_default)
        except Exception as e:
            raise SpamhamException(e, sys) from e

    @staticmethod
    def save_object(file_path: str, obj: object) -> None:
        try:
            os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
            with open(file_path, "wb") as file_obj:
                pickle.dump(obj, file_obj)
            logging.info("Saved object to %s", file_path)
        except Exception as e:
            raise SpamhamException(e, sys) from e

    @staticmethod
    def load_object(file_path: str) -> object:
        try:
            with open(file_path, "rb") as file_obj:
                return pickle.load(file_obj)
        except Exception as e:
            raise SpamhamException(e, sys) from e
