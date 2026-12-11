"""Fixed search route, recorded-result parity and recovery without paid calls."""
import copy
import gc
from html import escape
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from streamlit_dedup_engine import METHOD, LABEL

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / 'results/publication_dedup_v1/official50_v1/queries'


def recorded_result(qid='46', count=5):
    row = json.loads((SAVED / f'{qid}_deduplicated.json').read_text())
    return dict(query=row['query'], model=METHOD,
        results=copy.deepcopy(row['final_papers'][:count]),
        score_label='Haiku order (no numeric confidence)',
        comparison_requested=False, paper_store='postgres', index_source='postgres',
        bm25_backend='multifield', candidate_count=100,
        haiku_trace=copy.deepcopy(row['haiku_trace']),
        publication_dedup=copy.deepcopy(row['dedup_trace']),
        request_latency_seconds=row['measurements']['request_latency_seconds'],
        stage_rankings=copy.deepcopy(row['rankings']))


class FixedFrontend(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.feedback = Path(self.directory.name) / 'feedback.sqlite3'
        self.engine = Mock()
        self.engine.prepare.return_value = dict(preparation_seconds=0, extra_warmup_seconds=0, performed=False)
        self.engine.search.side_effect = lambda method, query, count, **kw: dict(recorded_result(count=count), query=query.strip())
        self.engine_patch = patch('streamlit_dedup_engine.DedupCachedSearch', return_value=self.engine)
        self.feedback_patch = patch('feedback_store.FEEDBACK_PATH', self.feedback)
        # A transport leak is a test failure, even if it would be only a free GET.
        self.http_patch = patch('haiku_live_client.HaikuLiveClient._http', side_effect=AssertionError('Network forbidden'))
        st.cache_resource.clear()
        self.engine_patch.start(); self.feedback_patch.start(); self.http_patch.start()

    def tearDown(self):
        st.cache_resource.clear(); gc.collect()
        self.http_patch.stop(); self.feedback_patch.stop(); self.engine_patch.stop()
        self.directory.cleanup()

    def app(self, **state):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60)
        for key, value in state.items():
            app.session_state[key] = value
        app.run()
        self.assertFalse(app.exception)
        return app

    def submit(self, app, query='a research question'):
        app.text_area[0].set_value(query)
        next(b for b in app.button if b.label == 'Search').click().run()
        self.assertFalse(app.exception)
        return app

    def test_only_query_and_search_are_exposed_and_startup_makes_no_search(self):
        app = self.app()
        self.assertEqual(len(app.text_area), 1)
        self.assertEqual([b.label for b in app.button], ['Search', recorded_result()['query']])
        self.assertEqual(len(app.selectbox), 0)
        self.assertEqual(len(app.checkbox), 0)
        self.engine.search.assert_not_called()
        self.engine.prepare.assert_called_once_with(METHOD, use_inverted=True, use_postgres=True)

    def test_stale_hidden_settings_cannot_change_fixed_route(self):
        app = self.app(trec_model='Original TF-IDF', trec_count=20,
            compare_versions=True, use_inverted_bm25=False, use_postgres_storage=False)
        self.submit(app)
        self.engine.search.assert_called_once_with(METHOD, 'a research question', 100,
            compare_versions=False, use_inverted=True, use_postgres=True)
        self.assertEqual(app.session_state['trec_result']['display_model'], LABEL)
        self.assertEqual(len(app.session_state['trec_result']['results']), 100)
        self.assertEqual(app.session_state['trec_visible_papers'], 5)

    def test_all50_recorded_papers_scores_and_order_survive_frontend_unchanged(self):
        app = self.app()
        for number in range(1, 51):
            expected = recorded_result(str(number), count=100)
            self.engine.search.side_effect = lambda *args, value=expected, **kw: copy.deepcopy(value)
            self.submit(app, expected['query'])
            actual = app.session_state['trec_result']
            self.assertEqual(actual['results'], expected['results'])
            self.assertEqual(actual['stage_rankings'], expected['stage_rankings'])
            self.assertEqual(actual['haiku_trace'], expected['haiku_trace'])
            self.assertEqual(actual['publication_dedup'], expected['publication_dedup'])
            headings = [item.value for item in app.markdown if 'class="paper-title"' in item.value]
            self.assertEqual(len(headings), 5)
            for heading, paper in zip(headings, expected['results'][:5]):
                self.assertIn(escape(paper['title']), heading)
        self.assertEqual(self.engine.search.call_count, 50)

    def test_blank_and_failed_replacements_preserve_previous_result(self):
        app = self.app(); self.submit(app)
        previous = copy.deepcopy(app.session_state['trec_result'])
        calls = self.engine.search.call_count
        self.submit(app, '   ')
        self.assertTrue(app.warning)
        self.assertEqual(self.engine.search.call_count, calls)
        self.assertEqual(app.session_state['trec_result'], previous)
        self.engine.search.side_effect = TimeoutError('fixture timeout')
        self.submit(app, 'a different query')
        self.assertTrue(app.error)
        self.assertIn('previous results', app.error[0].value)
        self.assertEqual(app.session_state['trec_result'], previous)
        self.assertTrue(any(previous['query'] in text.value for text in app.markdown))

    def test_old_nondefault_results_do_not_leak_into_fixed_app(self):
        old = recorded_result(); old['model'] = 'baseline'
        app = self.app(trec_result=old)
        self.assertNotIn('trec_result', app.session_state)
        self.assertFalse(app.subheader)

    def test_example_fills_query_without_search_and_allows_other_questions(self):
        app = self.app()
        example = recorded_result()['query']
        next(b for b in app.button if b.label == example).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text_area[0].value, example)
        self.engine.search.assert_not_called()
        self.submit(app, 'an arbitrary new scientific question')
        self.engine.search.assert_called_once_with(METHOD, 'an arbitrary new scientific question', 100,
            compare_versions=False, use_inverted=True, use_postgres=True)

    def test_cached_and_fallback_statuses_are_honest(self):
        app = self.app()
        cached = recorded_result()
        cached['result_cache'] = dict(hit=True, original_request_seconds=4.2, current_api_calls=0, current_api_cost_usd='0')
        cached['request_latency_seconds'] = .008
        self.engine.search.side_effect = lambda *args, **kw: copy.deepcopy(cached)
        self.submit(app)
        self.assertTrue(any('No new API charge' in item.value for item in app.info))
        self.assertEqual(app.session_state['trec_result']['results'], cached['results'])
        fallback = recorded_result()
        fallback['haiku_trace'].update(fallback=True, estimated_cost_usd=None, reason='fixture interrupted call')
        self.engine.search.side_effect = lambda *args, **kw: copy.deepcopy(fallback)
        self.submit(app)
        self.assertTrue(any('local ranking' in item.value for item in app.warning))
        self.assertTrue(any('Unknown' in item.value for item in app.markdown))

    def test_feedback_rerun_keeps_query_paper_results_and_skips_search(self):
        app = self.app(); self.submit(app)
        previous = copy.deepcopy(app.session_state['trec_result'])
        calls, preparations = self.engine.search.call_count, self.engine.prepare.call_count
        app.text_area[0].set_value('unsent text')
        next(b for b in app.button if b.label == 'Useful').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state['trec_result'], previous)
        self.assertEqual(self.engine.search.call_count, calls)
        self.assertEqual(self.engine.prepare.call_count, preparations)
        with sqlite3.connect(self.feedback) as db:
            row = db.execute('SELECT query,paper_id,search_model,label FROM usefulness_events').fetchone()
        self.assertEqual(row, (previous['query'], previous['results'][0]['document_id'], METHOD, 'useful'))

    def test_papers_precede_search_details_and_empty_state_is_clear(self):
        app = self.app(); self.submit(app)
        self.assertEqual([e.label for e in app.expander], ['Read abstract'] * 5 + ['Search details'])
        empty = recorded_result(); empty['results'] = []
        self.engine.search.side_effect = lambda *args, **kw: copy.deepcopy(empty)
        self.submit(app)
        self.assertTrue(any('No matching papers' in item.value for item in app.info))
        self.assertEqual([e.label for e in app.expander], ['Search details'])

    def more(self, app):
        next(b for b in app.button if b.key == 'trec_show_more').click().run()
        self.assertFalse(app.exception)

    def headings(self, app):
        return [item.value for item in app.markdown if 'class="paper-title"' in item.value]

    def test_show_more_reaches100_without_search_or_preparation_and_preserves_order(self):
        app = self.app(); self.submit(app)
        original = copy.deepcopy(app.session_state['trec_result'])
        searches, preparations = self.engine.search.call_count, self.engine.prepare.call_count
        for count in range(10, 101, 5):
            self.more(app)
            self.assertEqual(app.session_state['trec_visible_papers'], count)
            headings = self.headings(app)
            self.assertEqual(len(headings), count)
            for heading, paper in zip(headings, original['results'][:count]):
                self.assertIn(escape(paper['title']), heading)
            self.assertEqual(app.session_state['trec_result'], original)
        self.assertFalse(any(b.key == 'trec_show_more' for b in app.button))
        self.assertTrue(any('All 100 available papers are shown' in c.value for c in app.caption))
        self.assertEqual(self.engine.search.call_count, searches)
        self.assertEqual(self.engine.prepare.call_count, preparations)

    def test_small_result_pool_and_final_partial_page(self):
        for total in (0, 1, 3, 5, 8):
            result = recorded_result(count=total)
            self.engine.search.side_effect = lambda *args, value=result, **kw: copy.deepcopy(value)
            app = self.app(); self.submit(app)
            self.assertEqual(len(self.headings(app)), min(5, total))
            self.assertEqual(any(b.key == 'trec_show_more' for b in app.button), total > 5)
            if total > 5:
                button = next(b for b in app.button if b.key == 'trec_show_more')
                self.assertEqual(button.label, 'Show 3 more papers')
                self.more(app)
                self.assertEqual(len(self.headings(app)), total)
                self.assertFalse(any(b.key == 'trec_show_more' for b in app.button))

    def test_new_search_resets_count_but_blank_or_failed_search_keeps_expanded_results(self):
        app = self.app(); self.submit(app); self.more(app)
        previous = copy.deepcopy(app.session_state['trec_result'])
        self.submit(app, '   ')
        self.assertEqual(app.session_state['trec_visible_papers'], 10)
        self.engine.search.side_effect = TimeoutError('fixture timeout')
        self.submit(app, 'a failed search')
        self.assertEqual(app.session_state['trec_visible_papers'], 10)
        self.assertEqual(app.session_state['trec_result'], previous)
        self.engine.search.side_effect = lambda method, query, count, **kw: dict(recorded_result('1', count), query=query)
        self.submit(app, 'a successful new search')
        self.assertEqual(app.session_state['trec_visible_papers'], 5)
        self.assertEqual(len(self.headings(app)), 5)

    def test_expanded_feedback_and_unsent_query_do_not_repeat_search_or_collapse_results(self):
        app = self.app(); self.submit(app); self.more(app)
        previous = copy.deepcopy(app.session_state['trec_result'])
        calls = self.engine.search.call_count
        app.text_area[0].set_value('a different unsent question')
        self.more(app)
        self.assertEqual(app.session_state['trec_visible_papers'], 15)
        useful = [b for b in app.button if b.label == 'Useful']
        useful[5].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state['trec_visible_papers'], 15)
        self.assertEqual(len(self.headings(app)), 15)
        self.assertEqual(self.engine.search.call_count, calls)
        self.assertEqual(app.session_state['trec_result'], previous)
        with sqlite3.connect(self.feedback) as db:
            row = db.execute('SELECT query,paper_id,displayed_rank FROM usefulness_events').fetchone()
        self.assertEqual(row, (previous['query'], previous['results'][5]['document_id'], 6))


if __name__ == '__main__':
    unittest.main()
