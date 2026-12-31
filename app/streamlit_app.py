import os

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/api/v1")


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
