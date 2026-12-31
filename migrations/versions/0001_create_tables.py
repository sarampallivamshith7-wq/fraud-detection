"""create the three tables"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None


def created_at() -> sa.Column:
    return sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    op.create_table(
        "transactions",
        sa.Column("trans_id", sa.String(64), primary_key=True),
        sa.Column("card_hash", sa.String(64), nullable=False),
        sa.Column("ts", sa.DateTime(), nullable=False),
        sa.Column("amount", sa.Numeric(12, 2), nullable=False),
        sa.Column("merchant", sa.String(), nullable=False),
        sa.Column("category", sa.String(), nullable=False),
        sa.Column("lat", sa.Float(), nullable=False),
        sa.Column("long", sa.Float(), nullable=False),
        sa.Column("merch_lat", sa.Float(), nullable=False),
        sa.Column("merch_long", sa.Float(), nullable=False),
        created_at(),
    )
    op.create_index("ix_transactions_card_hash_ts", "transactions", ["card_hash", "ts"])
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("trans_id", sa.String(64), sa.ForeignKey("transactions.trans_id"),
                  nullable=False, unique=True),
        sa.Column("probability", sa.Float(), nullable=False),
        sa.Column("decision", sa.String(), nullable=False),
        sa.Column("reasons", postgresql.JSONB(), nullable=False),
        sa.Column("model_version", sa.String(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        created_at(),
    )
    op.create_table(
        "alerts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("prediction_id", sa.Integer(), sa.ForeignKey("predictions.id"),
                  nullable=False, unique=True),
        sa.Column("status", sa.String(), server_default="open", nullable=False),
        sa.Column("note", sa.String()),
        sa.Column("reviewed_at", sa.DateTime()),
        sa.CheckConstraint("status IN ('open', 'confirmed', 'false_alarm')",
                           name="ck_alert_status"),
    )


def downgrade() -> None:
    op.drop_table("alerts")
    op.drop_table("predictions")
    op.drop_table("transactions")
