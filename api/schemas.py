from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator


class TransactionIn(BaseModel):
    trans_id: str = Field(min_length=1, max_length=64)
    card_number: SecretStr = Field(min_length=8, max_length=19)  # hidden if printed
    ts: datetime
    amount: float = Field(gt=0, lt=1_000_000_000)
    merchant: str = Field(min_length=1)
    category: str = Field(min_length=1)
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)

    @field_validator("ts")
    @classmethod
    def drop_timezone(cls, ts: datetime) -> datetime:
        # the database and the training data use times without a zone
        return ts.astimezone(UTC).replace(tzinfo=None) if ts.tzinfo else ts


class ScoreOut(BaseModel):
    trans_id: str
    probability: float
    decision: str
    reasons: list[dict]
    model_version: str


class AlertReview(BaseModel):
    status: Literal["confirmed", "false_alarm"]
    note: str | None = Field(default=None, max_length=500)
