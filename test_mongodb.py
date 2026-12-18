
import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")

try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)

    client.admin.command("ping")

    print("MongoDB connected successfully!")

    db = client["documind_ai"]

    print("Database selected:", db.name)

except Exception as e:
    print("MongoDB connection failed:", e)
