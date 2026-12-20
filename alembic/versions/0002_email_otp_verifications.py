"""Add email_otp_verifications table for Stage 8.8 secure OTP registration.

Non-destructive migration: preserves all existing users, hazards, audit_logs,
and video_jobs rows.

Revision ID: 0002_email_otp_verifications
Revises: 0001_stage8_initial
Create Date: 2026-12-20
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_email_otp_verifications"
down_revision: Union[str, None] = "0001_stage8_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "email_otp_verifications" not in existing_tables:
        op.create_table(
            "email_otp_verifications",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("email", sa.String(255), nullable=False),
            sa.Column("otp_hash", sa.String(255), nullable=False),
            sa.Column("verification_token_hash", sa.String(128), nullable=True),
            sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
            sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("request_ip", sa.String(64), nullable=True),
            sa.Column("last_sent_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_email_otp_email", "email_otp_verifications", ["email"])
        op.create_index("ix_email_otp_status", "email_otp_verifications", ["status"])
        op.create_index("ix_email_otp_expires_at", "email_otp_verifications", ["expires_at"])
        op.create_index("ix_email_otp_request_ip", "email_otp_verifications", ["request_ip"])
        op.create_index(
            "ix_email_otp_token_hash",
            "email_otp_verifications",
            ["verification_token_hash"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "email_otp_verifications" in inspector.get_table_names():
        op.drop_table("email_otp_verifications")
