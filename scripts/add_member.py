"""Add a user to an organization with a role, creating the user if needed.

    MEMBER_PASSWORD=... python scripts/add_member.py demo@example.com index-demo viewer

For deployments with REGISTRATION_OPEN=false, e.g. a read-only demo account:
viewers can ask questions and read evaluation results but cannot upload,
delete or run evaluations. Connects with SYNC_DATABASE_URL (or a plain
DATABASE_URL). The password is read from MEMBER_PASSWORD, never an argument,
so it stays out of shell history; it is only needed when the user is new."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import hash_password
from app.models import Membership, Organization, User
from app.models.enums import Role


def main(email: str, org_slug: str, role: str) -> None:
    email = email.strip().lower()
    with Session(create_engine(get_settings().sync_database_url)) as s:
        org = s.execute(select(Organization).where(Organization.slug == org_slug)).scalar_one_or_none()
        if org is None:
            known = ", ".join(s.execute(select(Organization.slug)).scalars())
            sys.exit(f"no organization with slug '{org_slug}' (known: {known})")
        user = s.execute(select(User).where(User.email == email)).scalar_one_or_none()
        if user is None:
            password = os.environ.get("MEMBER_PASSWORD", "")
            if len(password) < 8:
                sys.exit("new user: set MEMBER_PASSWORD (8+ characters)")
            user = User(email=email, hashed_password=hash_password(password))
            s.add(user)
            s.flush()
            print(f"created user {email}")
        m = s.execute(select(Membership).where(Membership.user_id == user.id,
                                               Membership.organization_id == org.id)).scalar_one_or_none()
        if m is None:
            s.add(Membership(user_id=user.id, organization_id=org.id, role=Role(role)))
        else:
            m.role = Role(role)
        s.commit()
        print(f"{email} is now {role} in {org.name} ({org_slug})")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in {r.value for r in Role}:
        sys.exit(__doc__)
    main(*sys.argv[1:])
