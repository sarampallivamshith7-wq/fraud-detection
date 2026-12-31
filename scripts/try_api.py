import os

import httpx
from dotenv import load_dotenv

load_dotenv()
request = {
    "trans_id": "try-001", "card_number": "4000000000000000",
    "ts": "2020-06-21T12:14:25", "amount": 842.5, "merchant": "example_store",
    "category": "shopping_net", "lat": 36.07, "long": -81.17,
    "merch_lat": 36.01, "merch_long": -82.04,
}
response = httpx.post(
    "http://127.0.0.1:8000/api/v1/transactions/score",
    json=request, headers={"X-API-Key": os.environ["API_KEY"]}, timeout=30,
)
print(response.status_code, response.json())
