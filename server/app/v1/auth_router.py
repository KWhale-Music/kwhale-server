"""KWhale v1 auth routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from ..auth import (
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    RegisterRequest,
    change_user_password,
    check_login_throttle,
    check_register_throttle,
    clear_login_failures,
    current_user,
    login,
    logout_session,
    public_user,
    real_client_ip,
    record_login_failure,
    refresh_session,
    register,
    update_user_profile,
)
from ..errors import ProblemError
from .schemas import AuthResponse, PasswordChangeRequest, User, UserUpdate

router = APIRouter(prefix="/auth", tags=["auth"])
me_router = APIRouter(prefix="/me", tags=["me"])


@router.post("/register", response_model=AuthResponse, status_code=201)
async def register_endpoint(body: RegisterRequest, request: Request) -> dict:
    check_register_throttle(real_client_ip(request))
    return await register(body)


@router.post("/login", response_model=AuthResponse)
async def login_endpoint(body: LoginRequest, request: Request) -> dict:
    key = f"{real_client_ip(request)}:{body.email.strip().lower()}"
    check_login_throttle(key)
    try:
        result = await login(body)
    except ProblemError:
        record_login_failure(key)
        raise
    clear_login_failures(key)
    return result


@router.post("/refresh", response_model=AuthResponse)
async def refresh_endpoint(body: RefreshRequest) -> dict:
    return await refresh_session(body)


@router.post("/logout", status_code=204)
async def logout_endpoint(body: LogoutRequest) -> Response:
    await logout_session(body)
    return Response(status_code=204)


@me_router.get("", response_model=User)
async def get_me(user: dict = Depends(current_user)) -> User:
    return User(**public_user(user))


@me_router.patch("", response_model=User)
async def patch_me(body: UserUpdate, user: dict = Depends(current_user)) -> User:
    if body.display_name is None and body.email is None:
        return User(**public_user(user))
    updated = await update_user_profile(
        int(user["id"]),
        display_name=body.display_name,
        email=body.email,
    )
    return User(**public_user(updated))


@me_router.put("/password", status_code=204)
async def change_my_password(
    body: PasswordChangeRequest, user: dict = Depends(current_user)
) -> Response:
    await change_user_password(
        int(user["id"]),
        body.new_password,
        revoke_refresh_tokens=False,
    )
    return Response(status_code=204)
