from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.deps import get_current_user, get_org_membership, require_role
from app.core.exceptions import ConflictError
from app.core.responses import ok
from app.db.session import get_db
from app.models import Membership, User, Workspace
from app.models.enums import Role
from app.repositories import user_repo

router = APIRouter(prefix="/organizations", tags=["organizations"])


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    slug: str = Field(min_length=1, max_length=255, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


@router.get("")
async def list_my_orgs(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    orgs = await user_repo.list_user_orgs(db, user.id)
    return ok([{"id": str(o.id), "name": o.name, "slug": o.slug} for o in orgs])


@router.get("/{org_id}/workspaces")
async def list_workspaces(
    org_id: uuid.UUID,
    _m: Membership = Depends(get_org_membership),
    db: AsyncSession = Depends(get_db),
):
    ws = await user_repo.list_org_workspaces(db, org_id)
    return ok([{"id": str(w.id), "name": w.name, "slug": w.slug} for w in ws])


@router.post("/{org_id}/workspaces", status_code=201)
async def create_workspace(
    org_id: uuid.UUID,
    body: WorkspaceCreate,
    membership: Membership = Depends(require_role(Role.EDITOR)),
    db: AsyncSession = Depends(get_db),
):
    ws = Workspace(organization_id=org_id, name=body.name, slug=body.slug)
    db.add(ws)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictError(f"A workspace with slug '{body.slug}' already exists.") from exc
    return ok({"id": str(ws.id), "name": ws.name, "slug": ws.slug})
