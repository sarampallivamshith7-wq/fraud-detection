import httpx
from streamlit.testing.v1 import AppTest

ALERT = {
    "id": 1, "status": "open", "amount": 842.5, "category": "shopping_net",
    "merchant": "shop", "ts": "2020-06-21T12:14:25", "probability": 0.9,
    "reasons": [{"feature": "amount", "value": 842.5, "impact": 5.3}], "history": [],
}


def test_investigator_page_shows_alert_and_confirms_it(monkeypatch):
    sent = []

    def fake_request(method, url, **kwargs):
        if method == "PATCH":
            sent.append(kwargs["json"])
        body = [ALERT] if url.endswith(("/alerts", "/recent")) else ALERT
        if url.endswith("/stats"):
            body = {"scored": 1000, "alerts": 3, "alert_rate": 0.003,
                    "latency_ms_average": 40.0, "latency_ms_p95": 80.0}
        return httpx.Response(200, json=body, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", fake_request)
    monkeypatch.setenv("API_KEY", "test")
    page = AppTest.from_file("../app/streamlit_app.py", default_timeout=30).run()

    assert not page.exception
    assert page.metric[0].value == "$842.50"

    page.button[0].click().run()

    assert sent == [{"status": "confirmed", "note": None}]

    page.sidebar.radio[0].set_value("Live feed").run()

    assert not page.exception
    assert page.metric[0].value == "1,000"

    page.sidebar.radio[0].set_value("Performance").run()

    assert not page.exception
