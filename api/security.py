import hashlib
import hmac
import os


def hash_card(card_number: str, secret: str | None = None) -> str:
    """Keyed hash, so the real card number is never stored."""
    key = secret or os.environ["CARD_HASH_SECRET"]
    return hmac.new(key.encode(), str(card_number).encode(), hashlib.sha256).hexdigest()
