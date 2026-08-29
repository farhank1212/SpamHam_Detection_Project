import pandas as pd
from pymongo import MongoClient
import os
from dotenv import load_dotenv

# Load the .env file! 
load_dotenv()

# 1. Connect to your MongoDB cluster 
connection_string = os.getenv("MONGODB_URL_KEY")  # Load from environment variable
client = MongoClient(connection_string)

# Safety check: Prevent PyMongo from defaulting to localhost if the variable is missing
if not connection_string:
    raise ValueError("Could not find MONGODB_URL_KEY. Please check your .env file!")

# 2. Create (or connect to) a database and collection
db = client["SpamHam_Detection"]    # Name of your database
collection = db["EmailSMS_data"]   # Name of your collection

# 3. Read the CSV file
csv_file_path = 'notebooks\\spamham.csv'
df = pd.read_csv(csv_file_path)

# 4. Convert the CSV data to a dictionary format MongoDB understands
data_dict = df.to_dict("records")

# 5. Insert the data into MongoDB
collection.insert_many(data_dict)

print(f"Successfully uploaded {len(data_dict)} records to MongoDB!")