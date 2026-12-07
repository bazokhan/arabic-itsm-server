"""Users, sessions, password resets and API tokens (SQLite, stdlib crypto)."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import time

from fastapi import HTTPException, Request

from app.database import get_connection

SESSION_COOKIE = "itsm_session"
SESSION_TTL = 14 * 86400
RESET_TTL = 3600
TOKEN_TTL = 7 * 86400
MAX_ACTIVE_TOKENS = 3
TOKEN_PREFIX = "itsm_"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def admin_email() -> str:
    return os.getenv("ADMIN_EMAIL", "albaz2000eg@gmail.com").strip().lower()


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


# ── Passwords ────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_hex, dk_hex = stored.split("$")
        dk = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


def validate_credentials(email: str, password: str) -> str:
    email = (email or "").strip().lower()
    if not _EMAIL_RE.match(email) or len(email) > 254:
        raise HTTPException(status_code=400, detail="Invalid email address.")
    if not 8 <= len(password or "") <= 128:
        raise HTTPException(status_code=400, detail="Password must be 8-128 characters.")
    return email


# ── Users ────────────────────────────────────────────────────────────────────

def _user_dict(row) -> dict:
    return {
        "id": row["id"],
        "email": row["email"],
        "is_admin": row["email"].lower() == admin_email(),
        "created_at": row["created_at"],
    }


def create_user(email: str, password: str) -> dict:
    conn = get_connection()
    try:
        try:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash) VALUES (?, ?)", (email, hash_password(password))
            )
        except Exception:
            raise HTTPException(status_code=409, detail="An account with this email already exists.")
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()
        return _user_dict(row)
    finally:
        conn.close()


def get_user_by_email(email: str):
    conn = get_connection()
    try:
        return conn.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
    finally:
        conn.close()


def authenticate(email: str, password: str) -> dict:
    row = get_user_by_email(email or "")
    if not row or not verify_password(password or "", row["password_hash"]):
        raise HTTPException(status_code=401, detail="Wrong email or password.")
    return _user_dict(row)


def set_password(user_id: int, password: str) -> None:
    conn = get_connection()
    try:
        conn.execute("UPDATE users SET password_hash=? WHERE id=?", (hash_password(password), user_id))
        conn.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
        conn.commit()
    finally:
        conn.close()


def ensure_admin_user() -> None:
    """Create the admin account if missing; ADMIN_PASSWORD, when set, is its password.

    ADMIN_PASSWORD is the source of truth: it is re-applied at every start, so a
    password changed in the UI reverts to it on the next restart. Unset, the
    account is seeded once with a random password, as before.
    """
    email = admin_email()
    if not email:
        return
    password = os.getenv("ADMIN_PASSWORD", "")
    user = get_user_by_email(email)
    if not user:
        create_user(email, password or secrets.token_urlsafe(24))
        if not password:
            print(f"[ok] admin account created; use 'Forgot password' to set its password", flush=True)
        return
    if password and not verify_password(password, user["password_hash"]):
        set_password(user["id"], password)
        print("[ok] admin password set from ADMIN_PASSWORD", flush=True)


# ── Sessions ─────────────────────────────────────────────────────────────────

def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_sha(token), user_id, time.time() + SESSION_TTL),
        )
        conn.commit()
    finally:
        conn.close()
    return token


def delete_session(token: str) -> None:
    conn = get_connection()
    try:
        conn.execute("DELETE FROM sessions WHERE token_hash=?", (_sha(token),))
        conn.commit()
    finally:
        conn.close()


def user_from_session(token: str | None):
    if not token:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?",
            (_sha(token), time.time()),
        ).fetchone()
        return _user_dict(row) if row else None
    finally:
        conn.close()


# ── Password resets ──────────────────────────────────────────────────────────

def create_reset(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO password_resets (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_sha(token), user_id, time.time() + RESET_TTL),
        )
        conn.commit()
    finally:
        conn.close()
    return token


def consume_reset(token: str, new_password: str) -> None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM password_resets WHERE token_hash=? AND used=0 AND expires_at>?",
            (_sha(token or ""), time.time()),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=400, detail="Reset link is invalid or expired.")
        conn.execute("UPDATE password_resets SET used=1 WHERE token_hash=?", (row["token_hash"],))
        conn.commit()
        user_id = row["user_id"]
    finally:
        conn.close()
    set_password(user_id, new_password)


# ── API tokens ───────────────────────────────────────────────────────────────

def _token_dict(row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "prefix": row["prefix"],
        "created_at": row["created_at"],
        "expires_at": row["expires_at"],
        "last_used_at": row["last_used_at"],
    }


def list_tokens(user_id: int) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM api_tokens WHERE user_id=? AND revoked=0 AND expires_at>? ORDER BY created_at DESC",
            (user_id, time.time()),
        ).fetchall()
        return [_token_dict(r) for r in rows]
    finally:
        conn.close()


def create_token(user_id: int, name: str) -> dict:
    name = (name or "").strip()[:60] or "token"
    if len(list_tokens(user_id)) >= MAX_ACTIVE_TOKENS:
        raise HTTPException(status_code=400, detail=f"Maximum {MAX_ACTIVE_TOKENS} active tokens. Revoke one first.")
    raw = TOKEN_PREFIX + secrets.token_urlsafe(32)
    now = time.time()
    conn = get_connection()
    try:
        cur = conn.execute(
            "INSERT INTO api_tokens (user_id, name, token_hash, prefix, created_at, expires_at) VALUES (?,?,?,?,?,?)",
            (user_id, name, _sha(raw), raw[:12], now, now + TOKEN_TTL),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM api_tokens WHERE id=?", (cur.lastrowid,)).fetchone()
    finally:
        conn.close()
    return {**_token_dict(row), "token": raw}


def revoke_token(user_id: int, token_id: int) -> None:
    conn = get_connection()
    try:
        cur = conn.execute("UPDATE api_tokens SET revoked=1 WHERE id=? AND user_id=?", (token_id, user_id))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Token not found.")
    finally:
        conn.close()


def user_from_api_token(raw: str):
    """Returns (user, token_id) or raises 401 for a bad/expired token."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT t.id AS tid, u.* FROM api_tokens t JOIN users u ON u.id=t.user_id "
            "WHERE t.token_hash=? AND t.revoked=0 AND t.expires_at>?",
            (_sha(raw), time.time()),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=401, detail="Invalid, revoked or expired API token.")
        conn.execute("UPDATE api_tokens SET last_used_at=? WHERE id=?", (time.time(), row["tid"]))
        conn.commit()
        return _user_dict(row), row["tid"]
    finally:
        conn.close()


# ── Request identity ─────────────────────────────────────────────────────────

def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def identify(request: Request) -> dict:
    """
    Resolve caller: Bearer token > session cookie > anonymous IP.
    Returns {'kind': 'anon'|'user'|'admin', 'key': str, 'user': dict|None}.
    """
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        user, tid = user_from_api_token(auth[7:].strip())
        kind = "admin" if user["is_admin"] else "user"
        return {"kind": kind, "key": f"tok:{tid}", "user": user}
    user = user_from_session(request.cookies.get(SESSION_COOKIE))
    if user:
        kind = "admin" if user["is_admin"] else "user"
        return {"kind": kind, "key": f"user:{user['id']}", "user": user}
    return {"kind": "anon", "key": f"ip:{client_ip(request)}", "user": None}


def require_user(request: Request) -> dict:
    user = user_from_session(request.cookies.get(SESSION_COOKIE))
    if not user:
        raise HTTPException(status_code=401, detail="Login required.")
    return user


def require_admin(request: Request) -> dict:
    ident = identify(request)
    if not ident["user"]:
        raise HTTPException(status_code=401, detail="Login required.")
    if ident["kind"] != "admin":
        raise HTTPException(status_code=403, detail="Admin only.")
    return ident["user"]


def cleanup_expired() -> None:
    now = time.time()
    conn = get_connection()
    try:
        conn.execute("DELETE FROM sessions WHERE expires_at<?", (now,))
        conn.execute("DELETE FROM password_resets WHERE expires_at<? OR used=1", (now,))
        conn.execute("DELETE FROM api_tokens WHERE expires_at<? OR revoked=1", (now - 86400,))
        conn.execute("DELETE FROM visitors WHERE timestamp < datetime('now', '-30 days')")
        conn.commit()
    finally:
        conn.close()
