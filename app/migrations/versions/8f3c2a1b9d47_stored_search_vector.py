"""Store each chunk's tsvector for BM25 keyword search

Revision ID: 8f3c2a1b9d47
Revises: 46a52c895b80
Create Date: 2026-12-08

The keyword retriever now computes BM25 itself, which reads term frequencies
and chunk lengths from each chunk's tsvector. Storing it (a generated column)
means it is computed once on insert instead of for every chunk on every query.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "8f3c2a1b9d47"
down_revision: Union[str, Sequence[str], None] = "46a52c895b80"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE chunks ADD COLUMN search_vector tsvector "
               "GENERATED ALWAYS AS (to_tsvector('english', text)) STORED")
    op.execute("CREATE INDEX ix_chunks_search_vector ON chunks USING gin (search_vector)")
    op.execute("DROP INDEX IF EXISTS ix_chunks_text_fts")


def downgrade() -> None:
    op.execute("CREATE INDEX ix_chunks_text_fts ON chunks USING gin (to_tsvector('english', text))")
    op.execute("DROP INDEX IF EXISTS ix_chunks_search_vector")
    op.execute("ALTER TABLE chunks DROP COLUMN search_vector")
