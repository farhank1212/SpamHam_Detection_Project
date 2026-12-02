"""Load notebooks/spamham.csv into MongoDB.

    python upload_data_mongoDB.py            # refuses if the collection already has data
    python upload_data_mongoDB.py --replace  # empties the collection first (safe to re-run)
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

from src.constant.database import COLLECTION_NAME, DATABASE_NAME
from src.constant.env_variable import MONGODB_URL_KEY

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default=str(Path("notebooks") / "spamham.csv"))
parser.add_argument("--replace", action="store_true", help="delete existing documents before inserting")
args = parser.parse_args()

# BUG FIX: used to read an env var literally named "MONGODB_URL_KEY"; the app reads MONGO_DB_URL.
connection_string = os.getenv(MONGODB_URL_KEY)
if not connection_string:
    raise ValueError(f"Environment variable {MONGODB_URL_KEY} is not set. Check your .env file.")

collection = MongoClient(connection_string)[DATABASE_NAME][COLLECTION_NAME]

existing = collection.count_documents({})
if existing and not args.replace:
    raise SystemExit(
        f"{DATABASE_NAME}.{COLLECTION_NAME} already holds {existing} documents. "
        "Re-running would duplicate every row (and leak duplicates across train/test). Use --replace."
    )

df = pd.read_csv(args.csv, keep_default_na=False)
df = df.drop_duplicates(subset=["Message"]).reset_index(drop=True)

if args.replace:
    collection.delete_many({})
collection.insert_many(df.to_dict("records"))
print(f"Uploaded {len(df)} unique records to {DATABASE_NAME}.{COLLECTION_NAME}")
