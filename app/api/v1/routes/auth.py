from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.deps import get_current_user
from app.core.config import get_settings
from app.core.exceptions import ForbiddenError
from app.core.responses import ok
from app.db.session import get_db
from app.models import User
from app.schemas.auth import LoginRequest, RegisterRequest
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


class RefreshRequest(BaseModel):
    refresh_token: str


def _user_out(u: User) -> dict:
    return {"id": str(u.id), "email": u.email, "full_name": u.full_name}


@router.post("/register", status_code=201)
async def register(body: RegisterRequest, db: AsyncSession = Depends(get_db)):
    if not get_settings().registration_open:
        raise ForbiddenError("Sign-up is closed on this deployment.")
    user, access, refresh = await auth_service.register(
        db, email=body.email, password=body.password,
        full_name=body.full_name, organization_name=body.organization_name,
    )
    return ok({"user": _user_out(user), "access_token": access, "refresh_token": refresh})


@router.post("/login")
async def login(body: LoginRequest, db: AsyncSession = Depends(get_db)):
    user, access, refresh = await auth_service.authenticate(db, email=body.email, password=body.password)
    return ok({"user": _user_out(user), "access_token": access, "refresh_token": refresh})


@router.post("/refresh")
async def refresh(body: RefreshRequest, db: AsyncSession = Depends(get_db)):
    access, new_refresh = await auth_service.refresh_tokens(db, refresh_token=body.refresh_token)
    return ok({"access_token": access, "refresh_token": new_refresh})


@router.post("/logout")
async def logout(body: RefreshRequest, db: AsyncSession = Depends(get_db)):
    await auth_service.logout(db, refresh_token=body.refresh_token)
    return ok({"status": "logged_out"})


@router.get("/me")
async def me(user: User = Depends(get_current_user)):
    return ok(_user_out(user))
