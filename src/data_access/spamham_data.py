import sys
from typing import Optional

import pandas as pd

from src.configuration.mongo_db_connection import MongoDBClient
from src.constant.database import DATABASE_NAME
from src.exception import SpamhamException


class SpamhamData:
    """Export a MongoDB collection as a pandas DataFrame."""

    def __init__(self):
        try:
            self.mongo_client = MongoDBClient(database_name=DATABASE_NAME)
        except Exception as e:
            raise SpamhamException(e, sys)

    def export_collection_as_dataframe(self, collection_name: str, database_name: Optional[str] = None) -> pd.DataFrame:
        try:
            if database_name is None:
                collection = self.mongo_client.database[collection_name]
            else:
                # BUG FIX: used to index the wrapper object instead of the pymongo client
                collection = self.mongo_client.client[database_name][collection_name]
            df = pd.DataFrame(list(collection.find()))
            if "_id" in df.columns:
                df = df.drop(columns=["_id"])
            # (The old df.replace({"na": nan}) is gone: it also rewrote message TEXT.)
            return df
        except Exception as e:
            raise SpamhamException(e, sys)
