"""Enterprise Knowledge Platform - demo front-end.

Page 1 (Ask): a role switcher plus cited answers, to show permission-aware retrieval live.
Page 2 (Admin): pipeline runs, data quality, evaluation and access-test results from the gold tables.
"""
import os
import time

import pandas as pd
import streamlit as st

import admin_views
import data
import kp
import limits

APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "100"))
SESSION_LIMIT = int(os.environ.get("SESSION_LIMIT", "15"))

LEVEL_LABEL = {0: "public", 1: "internal", 2: "confidential"}
EXAMPLES = ["How many days of paid annual leave do full-time employees get?",
            "What was the root cause of incident INC-2057?",
            "What is the hotel nightly cap in standard cities?",
            "What is the CEO's favourite colour?"]

st.set_page_config(page_title="Knowledge Platform", layout="wide")


@st.cache_resource(ttl=6 * 3600, show_spinner="Loading the index from OneLake ...")
def get_index():
    return data.load_index()


@st.cache_data(ttl=300, show_spinner=False)
def get_table(name: str) -> pd.DataFrame:
    return data.read_table(name)


def gate() -> None:
    if st.session_state.get("authed"):
        return
    st.title("Enterprise Knowledge Platform")
    st.caption("Portfolio demo. Enter the access code you were given.")
    code = st.text_input("Access code", type="password")
    if st.button("Enter"):
        if limits.check_password(code, APP_PASSWORD):
            st.session_state["authed"] = True
            st.rerun()
        else:
            time.sleep(1)
            st.error("Wrong access code.")
    st.stop()


def escape(text: str) -> str:
    return text.replace("$", "\\$")          # otherwise "$180 ... $260" renders as maths


def set_question(text: str) -> None:
    st.session_state["q"] = text


def show_result(result: dict, role: str, ix: kp.Index) -> None:
    answer = result["answer"]
    if kp.is_refusal(answer):
        st.info(escape(answer))
    else:
        st.markdown(escape(answer))
    for flag in result["flags"]:
        st.warning(f"Automatic check raised: {flag}")

    seen = result["max_level_seen"]
    st.caption(f"Searched as **{role}** (clearance: {LEVEL_LABEL[kp.PRINCIPALS[role]]}). "
               f"Highest access level of any text given to the model: {LEVEL_LABEL.get(seen, 'none')}.")
    sources = list(dict.fromkeys(result["sources"]))
    if sources:
        level_of = dict(zip(ix.chunks.source_path, ix.chunks.access_level))
        st.dataframe(pd.DataFrame({"cited source": sources,
                                   "access level": [LEVEL_LABEL[level_of[s]] for s in sources]}),
                     hide_index=True)


def page_ask(ix: kp.Index) -> None:
    st.title("Ask the documents")
    st.caption("Synthetic corpus (Veridian Freight Co.). Answers cite their sources or say they can't find them.")
    role = st.sidebar.selectbox("Ask as", list(kp.PRINCIPALS), index=1)
    st.sidebar.caption(f"Can read: {LEVEL_LABEL[kp.PRINCIPALS[role]]} documents and below.")
    st.sidebar.info("The role switcher demonstrates the retrieval filter. It is not authentication - a real "
                    "deployment would take the role from the user's Entra sign-in.")
    st.sidebar.caption("Try the incident question as employee, then as leadership.")

    question = st.text_input("Question", key="q")
    st.write("Examples:")
    for i, ex in enumerate(EXAMPLES):
        st.button(ex, key=f"ex{i}", on_click=set_question, args=(ex,))

    if st.button("Ask", type="primary") and question.strip():
        asked = st.session_state.get("asked", 0)
        if asked >= SESSION_LIMIT:
            st.warning(f"Session limit of {SESSION_LIMIT} questions reached.")
        elif not limits.consume(DAILY_LIMIT):
            st.warning("The daily demo budget is used up. Please come back tomorrow.")
        else:
            st.session_state["asked"] = asked + 1
            try:
                with st.spinner("Searching and answering ..."):
                    result = ix.answer_as(question.strip(), role)
                show_result(result, role, ix)
            except Exception as exc:                      # keep details out of the UI
                st.error(f"Something went wrong ({type(exc).__name__}). Please try again.")


def section(title: str, build) -> None:
    st.subheader(title)
    try:
        st.dataframe(build(), hide_index=True)
    except Exception as exc:
        st.error(f"Could not load: {type(exc).__name__}: {str(exc)[:200]}")


def page_admin(ix: kp.Index) -> None:
    st.title("Admin")
    st.caption("Read directly from the Lakehouse gold tables (cached for 5 minutes).")
    if st.button("Reload data"):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()

    st.metric("Chunks in the search index", len(ix.chunks))
    st.caption(f"Questions asked today (all visitors): {limits.used_today()} of {DAILY_LIMIT}")
    section("Index by access level", lambda: admin_views.level_counts(ix.chunks))
    section("Pipeline runs (latest first)", lambda: admin_views.recent_runs(get_table("gold.pipeline_runs")))
    section("Ingestion runs", lambda: admin_views.recent_ingest(get_table("gold.ingest_runs")))
    section("Data quality - latest run", lambda: admin_views.latest_dq(get_table("gold.dq_results")))
    section("Answer evaluation", lambda: admin_views.answer_summary(get_table("gold.answer_eval")))
    section("Access-control test (leaks must be 0)", lambda: admin_views.access_summary(get_table("gold.access_eval")))


def main() -> None:
    gate()
    page = st.sidebar.radio("Page", ["Ask", "Admin"])
    ix = get_index()
    page_ask(ix) if page == "Ask" else page_admin(ix)


main()
