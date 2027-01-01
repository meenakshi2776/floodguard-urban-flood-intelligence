import time

import pandas as pd
import streamlit as st

from src import database, ui
from src.config import REPORT_STATUSES
from src.reporting import check_password, code_matches, delete_with_code, normalise_id
from src.validation import ValidationError

MEANING = {
    "Submitted": "Received. Nobody has looked at it yet.",
    "Under Review": "FloodGuard's moderator is checking it.",
    "Verified": "The moderator found it credible. This is not confirmation by any authority.",
    "Resolved": "The moderator was told, or saw, that the problem is over.",
    "Rejected": "The moderator judged it a duplicate, unclear or not about flooding.",
}


def details(engine, r: dict) -> None:
    st.html(f'<div class="fg-id">{r["report_id"]}</div>')
    a, b = st.columns([3, 2], gap="large")
    a.markdown(f"**{r['category']}** in {r['city']}, submitted {ui.to_ist(r['submitted_at'])}")
    a.markdown(f"**Status: {r['status']}.** {MEANING[r['status']]}")
    a.text(f"Where: {r['locality']}\n\n{r['description']}")  # st.text shows user text literally
    a.caption("Written by a member of the public. Not verified by any authority.")
    with b:
        st.markdown("**Status history**")
        for h in r["history"]:
            st.text(f"{ui.to_ist(h['changed_at'])}: {h['status']}" + (f"\n{h['note']}" if h["note"] else ""))
        with st.popover("See the photo or delete this report", icon=":material/lock:"):
            code = st.text_input("Deletion code", key=f"code_{r['report_id']}", type="password")
            if code and throttle():
                if not code_matches(r, code):
                    st.error("That code does not match this report.")
                else:
                    if r["has_image"]:
                        st.image(database.get_image(engine, r["report_id"]), caption="Your photo")
                    else:
                        st.caption("This report has no photo.")
                    if st.button("Delete this report permanently", type="primary"):
                        if delete_with_code(engine, r["report_id"], code):
                            st.session_state["deleted"] = r["report_id"]
                            st.session_state.pop("open_report", None)
                            st.rerun()


@st.cache_resource
def _failures() -> dict:
    return {"admin": []}


def throttle() -> bool:
    """Limit code guesses in a session. Codes have about 50 random bits, so this is a courtesy."""
    n = st.session_state["tries"] = st.session_state.get("tries", 0) + 1
    if n > 40:
        st.error("Too many attempts in this visit. Reload the page later.")
        return False
    return True


def lookup(engine) -> None:
    if st.session_state.get("deleted"):
        st.success(f"Report {st.session_state.pop('deleted')} was deleted, with its photo and history.")
    with st.form("find", border=False):
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        text = a.text_input("Report ID", placeholder="FG-260715-AB2CD3")
        if b.form_submit_button("Find report", type="primary"):
            st.session_state.pop("open_report", None)
            try:
                rid = normalise_id(text)
                if database.get_report(engine, rid):
                    st.session_state["open_report"] = rid
                else:
                    st.error("No report has this ID. It may have been deleted, or cleared when the demo restarted.")
            except ValidationError as exc:
                st.error(str(exc))
    if st.session_state.get("open_report"):
        r = database.get_report(engine, st.session_state["open_report"])
        if r:
            details(engine, r)


def recent(engine) -> None:
    st.subheader("Recent reports", anchor=False)
    df = database.list_reports(engine)
    if df.empty:
        st.info("No reports yet. The first one will appear here.")
        st.page_link("app_pages/4_Report_Waterlogging.py", label="Report waterlogging", icon=":material/add_a_photo:")
        return
    a, b = st.columns(2)
    status = a.multiselect("Status", REPORT_STATUSES, placeholder="Any status")
    city = b.multiselect("City", sorted(df["city"].unique()), placeholder="Any city")
    if status:
        df = df[df["status"].isin(status)]
    if city:
        df = df[df["city"].isin(city)]
    show = df[["report_id", "category", "city", "status", "submitted_at"]].head(200)
    show = show.assign(submitted_at=show["submitted_at"] + pd.Timedelta(hours=5, minutes=30))
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "report_id": "Report ID", "category": "Type", "city": "City", "status": "Status",
        "submitted_at": st.column_config.DatetimeColumn("Submitted (IST)", format="DD MMM YYYY, HH:mm")})


def moderator(engine) -> None:
    stored = ui.secret("ADMIN_PASSWORD_HASH")
    with st.expander("Moderator"):
        if not stored:
            st.caption("Moderation is switched off because no ADMIN_PASSWORD_HASH secret is set. See the README.")
            return
        if not st.session_state.get("moderator"):
            with st.form("signin"):
                pw = st.text_input("Moderator password", type="password")
                go = st.form_submit_button("Sign in")
            if go:
                fails = _failures()["admin"]
                fails[:] = [t for t in fails if t > time.time() - 900]
                if len(fails) >= 8:
                    st.error("Too many failed sign-ins. Try again in 15 minutes.")
                elif check_password(pw, stored):
                    st.session_state["moderator"] = True
                    st.rerun()
                else:
                    fails.append(time.time())
                    st.error("Wrong password.")
            return
        df = database.list_reports(engine)
        if df.empty:
            st.caption("There are no reports to review.")
        else:
            rid = st.selectbox("Report", df["report_id"], format_func=lambda i: " – ".join(df.set_index("report_id").loc[i, ["category", "city", "status"]]) + f" ({i})")
            r = database.get_report(engine, rid)
            st.text(f"Where: {r['locality']}\n\n{r['description']}")
            if r["has_image"]:
                st.image(database.get_image(engine, rid), width=420)
            with st.form("moderate"):
                status = st.selectbox("New status", REPORT_STATUSES, index=REPORT_STATUSES.index(r["status"]))
                note = st.text_input("Note shown in the history", max_chars=500)
                if st.form_submit_button("Save status", type="primary"):
                    database.set_status(engine, rid, status, note)
                    st.rerun()
            if st.checkbox("I want to delete this report permanently", key=f"sure_{rid}") and st.button("Delete report"):
                database.delete_report(engine, rid)
                st.rerun()
        if st.button("Sign out"):
            del st.session_state["moderator"]
            st.rerun()


ui.page("Track Reports", "Check the status of a report with its ID, or delete one you made.")
ui.storage_notice()
db = ui.engine()
lookup(db)
recent(db)
moderator(db)
