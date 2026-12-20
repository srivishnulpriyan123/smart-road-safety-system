"""Initial Stage 8 schema (users, hazards, audit_logs, video_jobs).

Non-destructive: checks existing table names so migrating an existing Stage 1-7
SQLite database preserves all existing `hazards` records and adds new tables.

Revision ID: 0001_stage8_initial
Revises:
Create Date: 2026-12-19
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_stage8_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "users" not in existing_tables:
        op.create_table(
            "users",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("email", sa.String(255), nullable=False, unique=True),
            sa.Column("full_name", sa.String(120), nullable=False, server_default=""),
            sa.Column("password_hash", sa.String(255), nullable=False),
            sa.Column("role", sa.String(32), nullable=False, server_default="citizen"),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_users_email", "users", ["email"], unique=True)
        op.create_index("ix_users_role", "users", ["role"])

    if "hazards" not in existing_tables:
        op.create_table(
            "hazards",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("hazard_type", sa.String(64), nullable=False),
            sa.Column("title", sa.String(120), nullable=False, server_default=""),
            sa.Column("description", sa.Text(), nullable=False),
            sa.Column("photo_path", sa.String(512), nullable=True),
            sa.Column("location_text", sa.String(255), nullable=True),
            sa.Column("latitude", sa.Float(), nullable=True),
            sa.Column("longitude", sa.Float(), nullable=True),
            sa.Column("severity", sa.String(32), nullable=False, server_default="Caution"),
            sa.Column("status", sa.String(32), nullable=False, server_default="Pending"),
            sa.Column("reported_by_user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("created_at", sa.String(64), nullable=False, server_default=""),
        )
        op.create_index("ix_hazards_hazard_type", "hazards", ["hazard_type"])
        op.create_index("ix_hazards_status", "hazards", ["status"])
    else:
        existing_cols = {c["name"] for c in inspector.get_columns("hazards")}
        if "title" not in existing_cols:
            op.add_column("hazards", sa.Column("title", sa.String(120), nullable=False, server_default=""))
        if "status" not in existing_cols:
            op.add_column("hazards", sa.Column("status", sa.String(32), nullable=False, server_default="Pending"))
        if "reported_by_user_id" not in existing_cols:
            with op.batch_alter_table("hazards") as batch:
                batch.add_column(sa.Column("reported_by_user_id", sa.Integer(), nullable=True))

    if "audit_logs" not in existing_tables:
        op.create_table(
            "audit_logs",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("action", sa.String(80), nullable=False),
            sa.Column("record_type", sa.String(64), nullable=False, server_default="hazard"),
            sa.Column("record_id", sa.String(64), nullable=True),
            sa.Column("previous_status", sa.String(32), nullable=True),
            sa.Column("new_status", sa.String(32), nullable=True),
            sa.Column("details", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_audit_logs_user_id", "audit_logs", ["user_id"])
        op.create_index("ix_audit_logs_action", "audit_logs", ["action"])

    if "video_jobs" not in existing_tables:
        op.create_table(
            "video_jobs",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("filename", sa.String(255), nullable=False),
            sa.Column("video_key", sa.String(512), nullable=False),
            sa.Column("status", sa.String(32), nullable=False, server_default="queued"),
            sa.Column("progress_pct", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("frames_processed", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_frames", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("result_json", sa.Text(), nullable=True),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_video_jobs_status", "video_jobs", ["status"])
        op.create_index("ix_video_jobs_owner_user_id", "video_jobs", ["owner_user_id"])


def downgrade() -> None:
    op.drop_table("video_jobs")
    op.drop_table("audit_logs")
    # Preserve `hazards` records during downgrade unless explicitly dropped manually.
    op.drop_table("users")
