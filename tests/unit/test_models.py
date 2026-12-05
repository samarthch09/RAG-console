"""Verify the ORM schema builds and round-trips on an in-memory SQLite DB.
This proves FK/constraint wiring is valid without needing Postgres."""
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from app.models import (
    Base, User, Organization, Membership, Workspace, KnowledgeBase, Document,
    Chunk, Conversation, Message, IngestionJob, EvaluationDataset, EvaluationRun,
)
from app.models.enums import Role, DocumentStatus

EXPECTED_TABLES = {
    "users", "organizations", "memberships", "workspaces", "knowledge_bases",
    "documents", "document_versions", "chunks", "conversations", "messages",
    "citations", "query_history", "ingestion_jobs", "api_usage", "audit_events",
    "evaluation_datasets", "evaluation_items", "evaluation_runs",
}


def test_metadata_has_all_tables():
    assert EXPECTED_TABLES.issubset(set(Base.metadata.tables.keys()))


def test_create_all_and_roundtrip():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    assert EXPECTED_TABLES.issubset(set(inspect(engine).get_table_names()))

    with Session(engine) as s:
        user = User(email="dev@index.io", hashed_password="x", full_name="Dev")
        org = Organization(name="Acme", slug="acme")
        s.add_all([user, org])
        s.flush()
        s.add(Membership(user_id=user.id, organization_id=org.id, role=Role.OWNER))
        ws = Workspace(organization_id=org.id, name="Default", slug="default")
        s.add(ws)
        s.flush()
        kb = KnowledgeBase(workspace_id=ws.id, name="Handbooks")
        s.add(kb)
        s.flush()
        doc = Document(
            knowledge_base_id=kb.id, workspace_id=ws.id, filename="h.pdf",
            content_hash="abc123", status=DocumentStatus.INDEXED, created_by=user.id,
        )
        s.add(doc)
        s.commit()

        got = s.get(User, user.id)
        assert got.email == "dev@index.io"
        assert len(got.memberships) == 1
        assert got.memberships[0].role is Role.OWNER
        assert s.get(Document, doc.id).status is DocumentStatus.INDEXED
