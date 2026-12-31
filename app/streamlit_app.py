import json
import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/api/v1")
REPORT = Path(__file__).with_name("report.json")


def api(method: str, path: str, **kwargs):
    """Call our API. The dashboard never touches the database itself."""
    try:
        response = httpx.request(
            method, f"{API_URL}{path}", timeout=30,
            headers={"X-API-Key": os.environ["API_KEY"]}, **kwargs,
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        st.error(f"Could not reach the API. Is it running? ({error})")
        st.stop()
    return response.json()


@st.fragment(run_every="3s")  # redraws only this part every 3 seconds
def live_feed():
    st.title("Live feed")
    stats = api("GET", "/stats")
    scored, alerts, rate = st.columns(3)
    scored.metric("Payments scored", f"{stats['scored']:,}")
    alerts.metric("Alerts", f"{stats['alerts']:,}")
    rate.metric("Alert rate", f"{stats['alert_rate']:.2%}")
    st.subheader("Latest payments")
    st.dataframe(api("GET", "/transactions/recent", params={"limit": 20}), width="stretch")


def investigator():
    st.title("Fraud investigator")
    status = st.selectbox("Show alerts", ["open", "confirmed", "false_alarm"])
    alerts = api("GET", "/alerts", params={"status": status, "limit": 200})

    if not alerts:
        st.info("No alerts here.")
        st.stop()

    by_id = {alert["id"]: alert for alert in alerts}
    alert_id = st.selectbox(
        f"{len(alerts)} alerts",
        by_id,
        format_func=lambda i: f"#{i}  ${by_id[i]['amount']:,.2f}  {by_id[i]['category']}",
    )
    alert = api("GET", f"/alerts/{alert_id}")

    left, middle, right = st.columns(3)
    left.metric("Amount", f"${alert['amount']:,.2f}")
    middle.metric("Fraud probability", f"{alert['probability']:.1%}")
    right.metric("Status", alert["status"])
    st.write(f"**{alert['merchant']}** · {alert['category']} · {alert['ts']}")

    st.subheader("Why it was flagged")
    for reason in alert["reasons"]:
        st.write(f"- {reason['feature']} = {reason['value']} (impact {reason['impact']:+.2f})")

    st.subheader("Earlier payments on this card")
    st.dataframe(alert["history"], width="stretch")

    note = st.text_input("Note", key=f"note-{alert_id}")
    confirm, dismiss = st.columns(2)
    choice = None
    if confirm.button("Confirm fraud"):
        choice = "confirmed"
    if dismiss.button("False alarm"):
        choice = "false_alarm"
    if choice:
        api("PATCH", f"/alerts/{alert_id}", json={"status": choice, "note": note or None})
        st.rerun()


def performance():
    st.title("Model performance")
    st.caption("Synthetic data. The review cost is an assumption.")
    if not REPORT.exists():
        st.info("Run: python -m scripts.make_report")
        st.stop()
    report = json.loads(REPORT.read_text())

    st.subheader("Final test (fraudTest)")
    for column, (name, value) in zip(st.columns(3), report["test"].items(), strict=True):
        column.metric(name, f"{value:.3f}")

    st.subheader("Calibration: predicted against actual")
    st.line_chart(report["calibration"], x="predicted", y=["actual", "predicted"])
    st.dataframe(report["calibration"], width="stretch")

    st.subheader(f"Threshold trade-off (in use: {report['threshold']:.3f})")
    st.dataframe(report["trade_off"], width="stretch")

    st.subheader("Response time of the live API")
    stats = api("GET", "/stats")
    average, p95 = st.columns(2)
    average.metric("Average", f"{stats['latency_ms_average'] or 0:.0f} ms")
    p95.metric("95th percentile", f"{stats['latency_ms_p95'] or 0:.0f} ms")


PAGES = {"Investigator": investigator, "Live feed": live_feed, "Performance": performance}
PAGES[st.sidebar.radio("Page", list(PAGES))]()
