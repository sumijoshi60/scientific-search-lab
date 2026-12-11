"""Disposable localhost UI preview using recorded papers; no live retrieval/API."""
import copy
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import streamlit as st
import requests
import streamlit_dedup_engine
from test_fixed_frontend import recorded_result


def block_http(*args, **kwargs):
    raise AssertionError('Live outbound HTTP is forbidden in this recorded UI preview')


requests.sessions.Session.request = block_http
RECORD = recorded_result('46')


class RecordedInterface:
    def prepare(self, *args, **kwargs):
        return dict(preparation_seconds=0, extra_warmup_seconds=0, performed=False)

    def search(self, name, query, count, **kwargs):
        if name != streamlit_dedup_engine.METHOD or query.strip() != RECORD['query'] or count != 5:
            raise ValueError('This preview only replays its one recorded example')
        assert kwargs == dict(compare_versions=False, use_inverted=True, use_postgres=True)
        return copy.deepcopy(RECORD)


streamlit_dedup_engine.DedupCachedSearch = RecordedInterface
# Isolate any test feedback from the real feedback database.
import feedback_store
feedback_store.FEEDBACK_PATH = Path(__file__).resolve().parent / '.preview-feedback.sqlite3'
st.session_state.setdefault('trec_query', RECORD['query'])
runpy.run_path(str(ROOT / 'app.py'), run_name='__main__')
st.info('Interface preview: saved evaluation papers only. No live search or paid API call is made here.')
