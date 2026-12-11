"""Recorded UI check; no neural loads or outbound HTTP calls."""
import copy
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import requests
import streamlit as st
import streamlit_dedup_engine
import feedback_store
from test_fixed_frontend import recorded_result


def blocked(*args, **kwargs):
    raise AssertionError("Outbound HTTP forbidden in this recorded UI check")


requests.sessions.Session.request = blocked
RECORD = recorded_result("46", count=100)


class RecordedInterface:
    def prepare(self, *args, **kwargs):
        return dict(performed=False)

    def search(self, name, query, count, **kwargs):
        assert name == streamlit_dedup_engine.METHOD and count == 100
        assert kwargs == dict(compare_versions=False, use_inverted=True, use_postgres=True)
        if query.strip() != RECORD["query"]:
            raise ValueError("Use the example question in this recorded check")
        st.session_state["verification_searches"] = st.session_state.get("verification_searches", 0) + 1
        return copy.deepcopy(RECORD)


streamlit_dedup_engine.DedupCachedSearch = RecordedInterface
feedback_store.FEEDBACK_PATH = Path(__file__).resolve().parent / ".preview-feedback.sqlite3"
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
st.caption(f"Verification only: saved papers, historical timing, no paid calls. Search calls: {st.session_state.get('verification_searches', 0)}.")
