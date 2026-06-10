"""Authentication endpoints — login and signup with file-based user store."""

import hashlib
import json
import secrets
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.utils.config_loader import PROJECT_ROOT
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])

# User store — stored in results/users.json (never committed with real credentials)
USERS_FILE = PROJECT_ROOT / "results" / "users.json"

# Active session tokens  {token: username}
_sessions: Dict[str, str] = {}


# ── helpers ────────────────────────────────────────────────────────────────────

def _hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def _load_users() -> Dict[str, str]:
    """Return {username: hashed_password}. Seed default admin if empty."""
    if USERS_FILE.exists():
        with open(USERS_FILE) as f:
            return json.load(f)
    # First-run: create default admin
    users = {"admin": _hash("admin123")}
    _save_users(users)
    return users


def _save_users(users: Dict[str, str]) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


# ── schemas ────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class SignupRequest(BaseModel):
    username: str
    password: str
    confirm_password: str


# ── routes ─────────────────────────────────────────────────────────────────────

@router.post("/login")
async def login(body: LoginRequest):
    users = _load_users()
    stored = users.get(body.username.strip())
    if not stored or stored != _hash(body.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")

    token = secrets.token_hex(32)
    _sessions[token] = body.username.strip()
    logger.info(f"User '{body.username}' logged in")
    return {"success": True, "username": body.username.strip(), "token": token}


@router.post("/signup")
async def signup(body: SignupRequest):
    username = body.username.strip()

    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters")
    if len(body.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    if body.password != body.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match")

    users = _load_users()
    if username in users:
        raise HTTPException(status_code=409, detail="Username already exists")

    users[username] = _hash(body.password)
    _save_users(users)
    logger.info(f"New user registered: '{username}'")

    token = secrets.token_hex(32)
    _sessions[token] = username
    return {"success": True, "username": username, "token": token}


@router.post("/logout")
async def logout(token: str):
    _sessions.pop(token, None)
    return {"success": True}


@router.get("/verify")
async def verify(token: str):
    username = _sessions.get(token)
    if not username:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    return {"success": True, "username": username}
