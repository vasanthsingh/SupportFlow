"""Authentication endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.db import get_db, utcnow
from app.security import (
    CurrentUser,
    audit,
    clear_auth_cookies,
    create_token,
    current_user,
    set_auth_cookies,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=1, max_length=200)


async def _authenticate(email: str, password: str, request: Request) -> dict:
    user = await get_db().users.find_one({"email": email.strip().lower(), "active": True})
    # Same error for unknown user and wrong password (no account enumeration).
    if not user or not verify_password(user["password_hash"], password):
        await audit(None, "auth.login_failed", "user", None, {"email": email}, request)
        raise HTTPException(401, "Invalid email or password")
    await get_db().users.update_one({"_id": user["_id"]}, {"$set": {"last_login_at": utcnow()}})
    return user


@router.post("/login", summary="Log in (sets HttpOnly session cookie + CSRF cookie)")
async def login(body: LoginRequest, request: Request, response: Response) -> dict:
    user = await _authenticate(body.email, body.password, request)
    token = create_token(str(user["_id"]), user["role"])
    set_auth_cookies(response, token)
    me = CurrentUser(id=str(user["_id"]), email=user["email"], name=user["name"], role=user["role"])
    await audit(me, "auth.login", "user", me.id, None, request)
    return {"user": me.to_dict()}


@router.post("/token", summary="Bearer token for API clients")
async def token(body: LoginRequest, request: Request) -> dict:
    user = await _authenticate(body.email, body.password, request)
    return {"access_token": create_token(str(user["_id"]), user["role"]), "token_type": "bearer"}


@router.post("/logout")
async def logout(response: Response, user: CurrentUser = Depends(current_user)) -> dict:
    clear_auth_cookies(response)
    return {"ok": True}


@router.get("/me")
async def me(user: CurrentUser = Depends(current_user)) -> dict:
    return {"user": user.to_dict()}
