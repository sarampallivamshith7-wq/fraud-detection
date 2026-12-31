import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import URL, CheckConstraint, ForeignKey, Index, Numeric, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def database_url() -> URL:
    return URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.environ["POSTGRES_PORT"]),
        database=os.environ["POSTGRES_DB"],
    )


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (Index("ix_transactions_card_hash_ts", "card_hash", "ts"),)

    trans_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    card_hash: Mapped[str] = mapped_column(String(64))
    ts: Mapped[datetime]
    amount: Mapped[float] = mapped_column(Numeric(12, 2, asdecimal=False))
    merchant: Mapped[str]
    category: Mapped[str]
    lat: Mapped[float]
    long: Mapped[float]
    merch_lat: Mapped[float]
    merch_long: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    trans_id: Mapped[str] = mapped_column(ForeignKey("transactions.trans_id"), unique=True)
    probability: Mapped[float]
    decision: Mapped[str]
    reasons: Mapped[list] = mapped_column(JSONB)
    model_version: Mapped[str]
    latency_ms: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint("status IN ('open', 'confirmed', 'false_alarm')", name="ck_alert_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), unique=True)
    status: Mapped[str] = mapped_column(server_default="open")
    note: Mapped[str | None]
    reviewed_at: Mapped[datetime | None]
