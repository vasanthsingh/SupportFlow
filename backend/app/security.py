"""Authentication, role-based access control, rate limiting, redaction and audit logging.

Authentication: a JWT in an HttpOnly cookie (SameSite=Lax, Secure in production) plus a
double-submit CSRF token for state-changing requests. API clients may instead send
``Authorization: Bearer <token>`` (not ambient, so no CSRF check is needed).
"""

from __future__ import annotations

import hmac
import re
import secrets
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response, status

from app.config import get_settings
from app.db import get_db, oid, utcnow

SESSION_COOKIE = "sf_session"
CSRF_COOKIE = "sf_csrf"
CSRF_HEADER = "x-csrf-token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

# ---------------------------------------------------------------- passwords
_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


# ---------------------------------------------------------------- RBAC
ROLES = ("admin", "supervisor", "agent", "analyst")

_SUPERVISOR = {
    "tickets:read_all", "tickets:write", "tickets:assign", "agent:run", "approvals:read",
    "approvals:decide", "escalations:create", "executions:read", "analytics:read",
    "knowledge:read", "tools:read", "settings:read",
}
_AGENT = {
    "tickets:read_assigned", "tickets:write", "agent:run", "approvals:read",
    "escalations:create", "executions:read", "knowledge:read", "tools:read",
}
_ANALYST = {
    "tickets:read_all", "executions:read", "analytics:read", "knowledge:read", "tools:read", "approvals:read",
}
_ADMIN_ONLY = {"users:manage", "settings:write", "knowledge:write", "audit:read", "chaos:run", "evaluations:run"}

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "admin": frozenset(_SUPERVISOR | _AGENT | _ANALYST | _ADMIN_ONLY),
    "supervisor": frozenset(_SUPERVISOR),
    "agent": frozenset(_AGENT),
    "analyst": frozenset(_ANALYST),
}


@dataclass(frozen=True)
class CurrentUser:
    id: str
    email: str
    name: str
    role: str

    @property
    def permissions(self) -> frozenset[str]:
        return ROLE_PERMISSIONS.get(self.role, frozenset())

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "email": self.email, "name": self.name, "role": self.role,
                "permissions": sorted(self.permissions)}


# ---------------------------------------------------------------- tokens
def create_token(user_id: str, role: str) -> str:
    s = get_settings()
    now = int(time.time())
    payload = {"sub": user_id, "role": role, "iat": now, "exp": now + s.jwt_ttl_minutes * 60, "jti": uuid.uuid4().hex}
    return jwt.encode(payload, s.jwt_secret.get_secret_value(), algorithm="HS256")


def decode_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, get_settings().jwt_secret.get_secret_value(), algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired session") from exc


def set_auth_cookies(response: Response, token: str) -> str:
    s = get_settings()
    csrf = secrets.token_urlsafe(32)
    max_age = s.jwt_ttl_minutes * 60
    response.set_cookie(SESSION_COOKIE, token, max_age=max_age, httponly=True, secure=bool(s.cookie_secure), samesite="lax", path="/")
    # Readable by JS on purpose: the frontend echoes it in the X-CSRF-Token header.
    response.set_cookie(CSRF_COOKIE, csrf, max_age=max_age, httponly=False, secure=bool(s.cookie_secure), samesite="lax", path="/")
    return csrf


def clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")


async def current_user(request: Request) -> CurrentUser:
    auth_header = request.headers.get("authorization", "")
    from_cookie = False
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    else:
        token = request.cookies.get(SESSION_COOKIE, "")
        from_cookie = True
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    claims = decode_token(token)
    if from_cookie and request.method not in SAFE_METHODS:
        sent = request.headers.get(CSRF_HEADER, "")
        expected = request.cookies.get(CSRF_COOKIE, "")
        if not sent or not expected or not hmac.compare_digest(sent, expected):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "CSRF token missing or invalid")
    user = await get_db().users.find_one({"_id": oid(claims["sub"], "user"), "active": True})
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found or disabled")
    current = CurrentUser(id=str(user["_id"]), email=user["email"], name=user["name"], role=user["role"])
    request.state.user = current
    return current


def require(permission: str):
    """Dependency factory: ``Depends(require("approvals:decide"))``."""

    async def checker(user: CurrentUser = Depends(current_user)) -> CurrentUser:
        if not user.can(permission):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing permission '{permission}'")
        return user

    return checker


# ---------------------------------------------------------------- rate limiting
class RateLimiter:
    """In-memory sliding-window limiter (per process).

    Good enough for a single API process. A multi-instance deployment would move this
    to a shared store; the interface would stay the same.
    """

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def hit(self, key: str, limit: int, window_s: float = 60.0) -> tuple[bool, int]:
        now = time.monotonic()
        q = self._hits[key]
        while q and now - q[0] > window_s:
            q.popleft()
        if len(q) >= limit:
            retry_after = int(window_s - (now - q[0])) + 1
            return False, retry_after
        q.append(now)
        return True, 0

    def reset(self) -> None:
        self._hits.clear()


rate_limiter = RateLimiter()


# ---------------------------------------------------------------- redaction
_EMAIL = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE = re.compile(r"\+?\d[\d\s().-]{8,}\d")
_SECRET_KEYS = re.compile(r"(pass(word)?|secret|token|api[_-]?key|authorization|cookie)", re.I)


def redact_text(text: str) -> str:
    text = _EMAIL.sub(r"\1***@\2", text)
    text = _CARD.sub("[REDACTED-CARD]", text)
    return _PHONE.sub("[REDACTED-PHONE]", text)


def redact(value: Any) -> Any:
    """Recursively mask PII and secrets before logging or storing diagnostic data."""
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if _SECRET_KEYS.search(str(k)) else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


# ---------------------------------------------------------------- audit
async def audit(
    actor: CurrentUser | dict[str, Any] | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    details: dict[str, Any] | None = None,
    request: Request | None = None,
) -> None:
    if isinstance(actor, CurrentUser):
        actor_doc = {"type": "human", "id": actor.id, "name": actor.name, "role": actor.role}
    elif isinstance(actor, dict):
        actor_doc = actor
    else:
        actor_doc = {"type": "system", "id": "system", "name": "SupportFlow"}
    await get_db().audit_logs.insert_one({
        "actor": actor_doc,
        "action": action,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "details": redact(details or {}),
        "ip": request.client.host if request and request.client else None,
        "created_at": utcnow(),
    })
