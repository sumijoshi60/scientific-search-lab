"""Isolated visual verification with saved records; never run live ranking."""
import copy
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import requests
import streamlit_dedup_engine
import feedback_store
from test_fixed_frontend import recorded_result


def block_http(*args, **kwargs):
    raise AssertionError("No live outbound HTTP in the recorded frontend check")


requests.sessions.Session.request = block_http
RECORD = recorded_result("46")


class RecordedInterface:
    def prepare(self, *args, **kwargs):
        return dict(preparation_seconds=0, extra_warmup_seconds=0, performed=False)

    def search(self, name, query, count, **kwargs):
        assert name == streamlit_dedup_engine.METHOD
        assert kwargs == dict(compare_versions=False, use_inverted=True, use_postgres=True)
        if query.strip() != RECORD["query"] or count != 5:
            raise ValueError("Use the example question for this recorded check")
        return copy.deepcopy(RECORD)


streamlit_dedup_engine.DedupCachedSearch = RecordedInterface
feedback_store.FEEDBACK_PATH = Path(__file__).resolve().parent / ".preview-feedback.sqlite3"
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")

import streamlit as st
st.info("Verification preview using saved paper records. The displayed latency is historical. No live search or paid API call is made here.")
