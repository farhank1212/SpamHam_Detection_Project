import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.constant.training_pipeline import LOG_DIR, LOG_FILE

# <project root>/logs/spamham.log  (root = two levels above this package)
_ROOT = Path(__file__).resolve().parents[2]
_handlers = [logging.StreamHandler(sys.stdout)]  # container friendly
try:
    _log_dir = _ROOT / LOG_DIR
    _log_dir.mkdir(parents=True, exist_ok=True)
    _handlers.append(
        RotatingFileHandler(_log_dir / LOG_FILE, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    )
except OSError:  # read-only filesystem: log to stdout only
    pass

logging.basicConfig(
    format="[ %(asctime)s ] %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=_handlers,
)
for _noisy in ("botocore", "boto3", "urllib3", "pymongo", "s3transfer"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
