from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Membership, Organization, User, Workspace


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    res = await db.execute(select(User).where(User.email == email.lower()))
    return res.scalar_one_or_none()


async def get_user(db: AsyncSession, user_id: uuid.UUID) -> User | None:
    return await db.get(User, user_id)


async def get_membership(db: AsyncSession, user_id: uuid.UUID, org_id: uuid.UUID) -> Membership | None:
    res = await db.execute(
        select(Membership).where(Membership.user_id == user_id, Membership.organization_id == org_id)
    )
    return res.scalar_one_or_none()


async def list_user_orgs(db: AsyncSession, user_id: uuid.UUID) -> list[Organization]:
    res = await db.execute(
        select(Organization).join(Membership).where(Membership.user_id == user_id).order_by(Organization.name)
    )
    return list(res.scalars().all())


async def list_org_workspaces(db: AsyncSession, org_id: uuid.UUID) -> list[Workspace]:
    res = await db.execute(
        select(Workspace).where(Workspace.organization_id == org_id).order_by(Workspace.name)
    )
    return list(res.scalars().all())
