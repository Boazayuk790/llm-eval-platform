import os

import pandas as pd
import requests
import streamlit as st

from evalkit.report import failure_analysis, markdown_report

st.set_page_config(page_title="evalkit dashboard", layout="wide")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def api_get(path, **params):
    response = requests.get(API_URL + path, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


st.title("evalkit dashboard")
st.caption("API: %s" % API_URL)

try:
    runs = api_get("/runs")
except requests.exceptions.RequestException as error:
    st.error("Could not reach the API: %s" % error)
    st.stop()

if not runs:
    st.info("No runs saved yet. Create one with POST /evaluate.")
    st.stop()


def label(run):
    return "%s | %s | %s" % (run["id"], run["provider"], run["label"] or "no label")


options = {label(r): r["id"] for r in runs}

st.header("Run details")
chosen = st.selectbox("Run", list(options))
run_id = options[chosen]
report = api_get("/runs/%d" % run_id)
analysis = failure_analysis(report)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Questions", analysis["total"])
c2.metric("Failed calls", analysis["errors"])
acc = analysis["accuracy_on_answered"]
c3.metric("Exact match (answered only)", "n/a" if acc is None else "%.0f%%" % (acc * 100))
c4.metric("Mean latency", "%.2f s" % report["summary"].get("mean_latency_s", 0.0))
if analysis["errors"]:
    st.warning(
        "%d call(s) failed and are not counted as wrong answers here. "
        "The stored summary counts them as wrong." % analysis["errors"]
    )

frame = pd.DataFrame(report["results"])
st.dataframe(frame, use_container_width=True)

st.subheader("Failure analysis")
if analysis["wrong_rows"]:
    st.write("Wrong answers")
    st.dataframe(
        pd.DataFrame(analysis["wrong_rows"])[["id", "question", "reference", "prediction"]],
        use_container_width=True,
    )
if analysis["errored_rows"]:
    st.write("Failed calls")
    st.dataframe(
        pd.DataFrame(analysis["errored_rows"])[["id", "question", "error"]],
        use_container_width=True,
    )
if not analysis["wrong_rows"] and not analysis["errored_rows"]:
    st.success("No wrong answers or failed calls in this run.")

st.header("Compare two runs")
col_a, col_b = st.columns(2)
baseline = col_a.selectbox("Baseline", list(options), key="baseline")
candidate = col_b.selectbox("Candidate", list(options), key="candidate")
tolerance = st.slider("Tolerance (ignore F1 drops up to)", 0.0, 1.0, 0.0, 0.05)

comparison = None
if st.button("Compare"):
    comparison = api_get(
        "/compare",
        baseline=options[baseline],
        candidate=options[candidate],
        tolerance=tolerance,
    )
    s = comparison["summary"]
    st.write(
        "Regressions: %d | Improvements: %d | Unchanged: %d | Not comparable: %d"
        % (s["regressions"], s["improvements"], s["unchanged"], s["not_comparable"])
    )
    st.dataframe(pd.DataFrame(comparison["rows"]), use_container_width=True)

st.header("Download")
st.download_button(
    "Download results (CSV)",
    data=frame.to_csv(index=False),
    file_name="run_%d_results.csv" % run_id,
    mime="text/csv",
)
st.download_button(
    "Download report (Markdown)",
    data=markdown_report(run_id, report, comparison),
    file_name="run_%d_report.md" % run_id,
    mime="text/markdown",
)