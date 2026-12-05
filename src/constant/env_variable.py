# The values below are the NAMES of environment variables (not their values).
MONGODB_URL_KEY = "MONGO_DB_URL"
AWS_ACCESS_KEY_ID_ENV_KEY = "AWS_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY_ENV_KEY = "AWS_SECRET_ACCESS_KEY"
AWS_DEFAULT_REGION = "AWS_DEFAULT_REGION"
TRAIN_API_TOKEN_ENV_KEY = "TRAIN_API_TOKEN"
STORAGE_BACKEND_ENV_KEY = "STORAGE_BACKEND"      # "both" (default) | "s3" | "local"
LOCAL_MODEL_DIR_ENV_KEY = "LOCAL_MODEL_DIR"      # folder for the local copy (default: model_store)
DATA_SOURCE_ENV_KEY = "DATA_SOURCE"              # "auto" (default: MongoDB, CSV only as fallback) | "mongo" | "csv"
CSV_DATA_PATH_ENV_KEY = "CSV_DATA_PATH"          # CSV used when DATA_SOURCE is csv/auto (default: notebooks/spamham.csv)
