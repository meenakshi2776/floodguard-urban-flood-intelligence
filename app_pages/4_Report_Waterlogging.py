import time

import streamlit as st

from src import ui
from src.config import CITIES, INCIDENT_CATEGORIES
from src.reporting import submit_report
from src.validation import DESCRIPTION_LIMITS, IMAGE_EXTENSIONS, LOCALITY_LIMITS, MAX_IMAGE_BYTES, ValidationError

SESSION_LIMIT, HOURLY_LIMIT = 5, 60


@st.cache_resource
def _recent_times() -> list[float]:
    """Submission times across all visitors, to slow down automated abuse."""
    return []


def over_limit() -> str | None:
    times = _recent_times()
    times[:] = [t for t in times if t > time.time() - 3600]
    if st.session_state.get("sent", 0) >= SESSION_LIMIT:
        return f"You have sent {SESSION_LIMIT} reports in this visit, which is the limit."
    if len(times) >= HOURLY_LIMIT:
        return "FloodGuard is receiving too many reports right now. Try again in an hour."
    return None


def receipt(r) -> None:
    st.success("Report saved. Copy both codes now: the deletion code is not shown again.", icon=":material/check_circle:")
    a, b = st.columns(2)
    a.caption("Report ID, to check its status")
    a.code(r.report_id, language=None)
    b.caption("Deletion code, to remove it later")
    b.code(r.delete_code, language=None)
    st.markdown("Its status is **Submitted**. Nobody has checked it, and it has not been sent to any municipal authority. For a danger to life, call **112**.")
    x, y, _ = st.columns([1, 1, 2])
    if x.button("Report something else"):
        del st.session_state["receipt"]
        st.rerun()
    y.page_link("app_pages/5_Track_Reports.py", label="Track reports", icon=":material/fact_check:")


def form() -> None:
    with st.form("report"):
        a, b = st.columns(2, gap="large")
        category = a.selectbox("What did you see?", INCIDENT_CATEGORIES, index=None, placeholder="Choose an incident type")
        city = a.selectbox("City", [*CITIES, "Other"], index=None, placeholder="Choose a city")
        locality = a.text_input("Street, area or landmark", max_chars=LOCALITY_LIMITS[1], placeholder="For example: underpass near the bus stand")
        description = a.text_area("Describe it", max_chars=DESCRIPTION_LIMITS[1], height=140, placeholder="How deep is the water, since when, and is the road passable?")
        photo = b.file_uploader(f"Photo (optional, up to {MAX_IMAGE_BYTES // 1024 // 1024} MB)", type=IMAGE_EXTENSIONS, max_upload_size=MAX_IMAGE_BYTES // 1024 // 1024, help="Avoid faces and number plates. Location data hidden in the photo is removed.")
        b.markdown("Exact position (optional)")
        p, q = b.columns(2)
        lat = p.number_input("Latitude", value=None, min_value=-90.0, max_value=90.0, format="%.5f", placeholder="18.52043")
        lon = q.number_input("Longitude", value=None, min_value=-180.0, max_value=180.0, format="%.5f", placeholder="73.85674")
        share = b.checkbox("Show this position on the public map")
        b.caption("FloodGuard never reads your device location. Leave these blank if the spot is your home.")
        sent = st.form_submit_button("Submit report", type="primary")
    if not sent:
        return
    problem = over_limit()
    if problem:
        st.error(problem)
        return
    if not category or not city:
        st.error("Choose an incident type and a city.")
        return
    try:
        with st.spinner("Saving your report"):
            st.session_state["receipt"] = submit_report(
                ui.engine(), category=category, city=city, locality=locality, description=description,
                latitude=lat, longitude=lon, show_on_map=share, image=photo.getvalue() if photo else None)
    except ValidationError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        print(f"Report not saved: {type(exc).__name__}")
        st.error("The report could not be saved because the database did not respond. Nothing was stored. Try again in a minute.")
        return
    _recent_times().append(time.time())
    st.session_state["sent"] = st.session_state.get("sent", 0) + 1
    st.rerun()


ui.page("Report Waterlogging", "Tell others about a flooded road, an overflowing drain or a blocked one. It takes about a minute and needs no account.")
if st.session_state.get("receipt"):
    receipt(st.session_state["receipt"])
else:
    ui.storage_notice()
    form()
with st.expander("How your report and photo are handled"):
    st.markdown("""
- **Shown publicly:** incident type, city, date and status. Your position appears on the map only if you tick the box.
- **Shown only to someone with the report ID:** the street or landmark and your description.
- **Your photo** is visible only to you, with the deletion code, and to FloodGuard's moderator. It is resized and saved as a new file without the original name or hidden location data.
- **Not collected:** your name, phone number, email or device location.
- **Deleting:** use the report ID and deletion code on the Track Reports page. The report, its photo and its history are erased.
- Reports are observations by members of the public. They are not verified by, or sent to, any authority.
""")
