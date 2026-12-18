"""MongoDB Atlas connection for DocuMind AI.

The URI must be supplied through .env (local) or Streamlit secrets (deployment).
Never print or log the URI because it contains credentials.
"""
from pathlib import Path
import os

import certifi
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import OperationFailure, PyMongoError

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)


def _setting(name: str):
    value = os.getenv(name)
    if value:
        return value.strip()
    try:
        value = st.secrets.get(name)
        return value.strip() if value else None
    except Exception:
        return None


MONGO_URI = _setting("MONGO_URI")
if not MONGO_URI:
    raise RuntimeError(
        "MONGO_URI is missing. Add it to .env beside app.py, or add it to Streamlit Cloud Secrets."
    )
if not MONGO_URI.startswith(("mongodb+srv://", "mongodb://")):
    raise RuntimeError("MONGO_URI must start with mongodb+srv:// or mongodb://.")

client = MongoClient(
    MONGO_URI,
    tls=True,
    tlsCAFile=certifi.where(),
    serverSelectionTimeoutMS=12000,
    connectTimeoutMS=12000,
    socketTimeoutMS=20000,
    retryWrites=True,
    appname="DocuMindAI",
)

try:
    client.admin.command("ping")
except OperationFailure as exc:
    client.close()
    if getattr(exc, "code", None) == 8000 or "authentication failed" in str(exc).lower() or "bad auth" in str(exc).lower():
        raise RuntimeError(
            "MongoDB rejected the credentials (bad auth). In Atlas, open Security > Database Access, "
            "reset the database user's password, then update MONGO_URI in .env. Use the database "
            "username, not your Atlas sign-in email. URL-encode special characters in the password."
        ) from None
    raise RuntimeError(f"MongoDB rejected the request: {exc}") from None
except PyMongoError as exc:
    client.close()
    raise RuntimeError(
        "Could not connect to MongoDB Atlas. Check that Cluster0 is active, your current IP is "
        "allowed under Network Access, and the network permits outbound TLS on port 27017. "
        f"Details: {exc}"
    ) from None


db = client["documind_ai"]
users_collection = db["users"]
chat_collection = db["chat_history"]
search_collection = db["search_history"]

# Creating indexes also verifies that the database user has the required permissions.
users_collection.create_index([("email", ASCENDING)], unique=True)
chat_collection.create_index([("user_id", ASCENDING), ("updated_at", DESCENDING)])
search_collection.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
