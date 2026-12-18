"""Account registration and login helpers for DocuMind AI."""
import re
import bcrypt
from pymongo.errors import DuplicateKeyError
from mongodb import users_collection


def register_user(name: str, email: str, password: str):
    name = (name or "").strip()
    email = (email or "").strip().lower()
    password = password or ""

    if len(name) < 2:
        return False, "Please enter your name (at least 2 characters)."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Please enter a valid email address."
    if len(password) < 8:
        return False, "Use a password with at least 8 characters."
    if len(password.encode("utf-8")) > 72:
        return False, "Please use a password of at most 72 UTF-8 bytes."

    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
    try:
        users_collection.insert_one({"name": name, "email": email, "password": password_hash})
        return True, "Account created successfully. You can now sign in."
    except DuplicateKeyError:
        return False, "An account with this email already exists."


def login_user(email: str, password: str):
    email = (email or "").strip().lower()
    password = password or ""
    if not email or not password or len(password.encode("utf-8")) > 72:
        return None

    user = users_collection.find_one({"email": email})
    if not user:
        return None
    stored_hash = user.get("password")
    if isinstance(stored_hash, str):
        stored_hash = stored_hash.encode("utf-8")
    if not isinstance(stored_hash, (bytes, bytearray)):
        return None
    try:
        valid = bcrypt.checkpw(password.encode("utf-8"), bytes(stored_hash))
    except (TypeError, ValueError):
        return None
    if not valid:
        return None
    return {"id": str(user["_id"]), "name": user.get("name", "User"), "email": user["email"]}
