import csv
import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest
from test_ui_helpers import baseline_app


ROOT = Path(__file__).resolve().parent


class StreamlitChecks(unittest.TestCase):
    def test_a_tinybert_four_way_comparison_matches_saved_results(self):
        app=baseline_app(str(ROOT/'app_lab.py'),default_timeout=180).run()
        app.checkbox(key="compare_versions").check()
        self.assertEqual(app.selectbox(key='trec_model').value,'Original TF-IDF')
        queries={q['_id']:q['text'] for q in json.loads((ROOT/'results/tinybert_rerank/queries.json').read_text())}
        folders={'bm25':'semantic_hybrid/bm25_control','bm25_rocchio':'bm25_rocchio/expanded',
                 'hybrid':'semantic_hybrid/hybrid','tinybert':'tinybert_rerank/reranked'}
        traces={t['query_id']:t for t in map(json.loads,(ROOT/'results/tinybert_rerank/traces.jsonl').read_text().splitlines())}
        app.selectbox(key='trec_model').select('Hybrid + TinyBERT')
        for qid,count in [('46',10),('46',20),('8',10)]:
            app.text_area[0].set_value(queries[qid])
            app.selectbox(key='trec_count').select(count)
            app.button[0].click().run()
            self.assertEqual(len(app.exception),0)
            self.assertEqual(len(app.error),0)
            result=app.session_state['trec_result']
            self.assertEqual(result['hybrid_candidate_count'],100)
            self.assertEqual(result['rerank_trace']['candidates'],100)
            self.assertEqual(result['candidate_counts'],dict(bm25=1000,semantic=1000))
            self.assertEqual(result['rerank_trace']['truncated_ids'],traces[qid]['truncated_ids'])
            saved={}
            for method,folder in folders.items():
                with (ROOT/'results'/folder/'rankings.tsv').open() as stream:
                    saved[method]=[r for r in csv.DictReader(stream,delimiter='\t') if r['query_id']==qid]
                actual=result['comparisons'][method]['results'];expected=saved[method][:count]
                self.assertEqual(len(actual),count)
                self.assertEqual([r['document_id'] for r in actual],[r['document_id'] for r in expected])
                for a,b in zip(actual,expected):
                    self.assertAlmostEqual(a['score'],float(b['score']),places=6 if method=='tinybert' else 12)
            before={d['document_id']:int(d['rank']) for d in saved['hybrid']}
            after={d['document_id']:int(d['rank']) for d in saved['tinybert']}
            self.assertEqual(len(result['rank_movements']),100)
            self.assertEqual({d['document_id'] for d in result['rank_movements']},set(before))
            for d in result['rank_movements']:
                self.assertEqual(d['hybrid_rank'],before[d['document_id']])
                self.assertEqual(d['reranked_rank'],after[d['document_id']])
                self.assertEqual(d['change'],d['hybrid_rank']-d['reranked_rank'])
            for title in ['Original BM25','BM25 + Rocchio','Hybrid retrieval','Hybrid + TinyBERT']:
                self.assertTrue(any(h.value==title for h in app.subheader))
            self.assertTrue(any('Hybrid rank' in c.value for c in app.caption))
            self.assertTrue(any(e.label=='Show TinyBERT rank changes' for e in app.expander))
            if qid=='46' and count==20:
                self.assertTrue(result['cached_measurements'])
                direct=next(d for d in result['results'] if d['document_id']=='tw3luwll')
                self.assertEqual((direct['hybrid_rank'],direct['rank']),(22,2))
        novel='airborne coronavirus spread in indoor rooms'
        self.assertNotIn(novel,queries.values())
        app.text_area[0].set_value(novel)
        app.selectbox(key='trec_count').select(5)
        app.button[0].click().run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.error),0)
        result=app.session_state['trec_result']
        self.assertEqual(result['model'],'tinybert')
        self.assertEqual(len(result['results']),5)
        self.assertEqual(result['rerank_trace']['candidates'],100)
        app.text_area[0].set_value('   ')
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertNotIn('trec_result',app.session_state)
        app.selectbox(key='trec_model').select('Original TF-IDF')
        app.text_area[0].set_value(queries['46'])
        app.button[0].click().run()
        self.assertEqual(app.session_state['trec_result']['model'],'baseline')
        self.assertNotIn('rerank_trace',app.session_state['trec_result'])
        self.assertEqual(len(app.exception),0)

    def test_all_four_semantic_hybrid_versions_match_saved_results(self):
        app = baseline_app(str(ROOT / "app_lab.py"), default_timeout=180).run()
        app.checkbox(key="compare_versions").check()
        self.assertEqual(app.selectbox(key="trec_model").value, "Original TF-IDF")
        queries = {q["_id"]:q["text"] for q in json.loads((ROOT/"results/semantic_hybrid/queries.json").read_text())}
        folders = {"bm25":"semantic_hybrid/bm25_control", "bm25_rocchio":"bm25_rocchio/expanded",
                   "semantic":"semantic_hybrid/semantic", "hybrid":"semantic_hybrid/hybrid"}

        def compare(rows, method, qid, count):
            with (ROOT / "results" / folders[method] / "rankings.tsv").open() as f:
                expected = [r for r in csv.DictReader(f, delimiter="\t") if r["query_id"]==qid][:count]
            self.assertEqual(len(rows),count)
            self.assertEqual([r["document_id"] for r in rows],[r["document_id"] for r in expected])
            for actual,saved in zip(rows,expected):
                self.assertAlmostEqual(actual["score"],float(saved["score"]),places=6 if method=="semantic" else 12)

        app.selectbox(key="trec_model").select("Hybrid retrieval")
        for qid,count in [("46",10),("46",20),("48",10)]:
            app.text_area[0].set_value(queries[qid])
            app.selectbox(key="trec_count").select(count)
            app.button[0].click().run()
            self.assertEqual(len(app.exception),0)
            self.assertEqual(len(app.error),0)
            result=app.session_state["trec_result"]
            self.assertEqual(result["candidate_counts"],dict(bm25=1000,semantic=1000))
            for method in folders:
                compare(result["comparisons"][method]["results"],method,qid,count)
            compare(result["results"],"hybrid",qid,count)
            self.assertEqual(result["comparisons"]["hybrid"]["score_label"],"RRF score")
            for title in ["Original BM25","BM25 + Rocchio","Semantic search","Hybrid retrieval"]:
                self.assertTrue(any(h.value==title for h in app.subheader))
            self.assertTrue(any("1 / (60 + BM25 rank)" in m.value for m in app.markdown))
        # Standalone semantic uses the same complete candidate list for this query.
        app.selectbox(key="trec_model").select("Semantic search — exploratory")
        app.selectbox(key="trec_count").select(5)
        app.button[0].click().run()
        result=app.session_state["trec_result"]
        compare(result["results"],"semantic","48",5)
        self.assertNotIn("comparisons",result)
        app.text_area[0].set_value("   ")
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertNotIn("trec_result",app.session_state)
        # New text is encoded/retrieved, rather than looked up in saved evaluations.
        novel="airborne coronavirus spread in indoor rooms"
        self.assertNotIn(novel,queries.values())
        app.text_area[0].set_value(novel)
        app.button[0].click().run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.error),0)
        result=app.session_state["trec_result"]
        self.assertEqual(result["model"],"semantic")
        self.assertEqual(len(result["results"]),5)
        app.selectbox(key="trec_model").select("Original TF-IDF")
        app.button[0].click().run()
        self.assertEqual(app.session_state["trec_result"]["model"],"baseline")
        self.assertNotIn("comparisons",app.session_state["trec_result"])
        self.assertEqual(len(app.exception),0)

    def test_bm25_feedback_matches_saved_rankings_and_accepts_new_queries(self):
        app = baseline_app(str(ROOT / "app_lab.py"), default_timeout=120).run()
        app.checkbox(key="compare_versions").check()
        self.assertEqual(app.selectbox(key="trec_model").value, "Original TF-IDF")
        app.selectbox(key="trec_model").select("BM25 + Rocchio-style feedback")
        traces = {t["query_id"]: t for t in map(json.loads, (ROOT / "results/bm25_rocchio/feedback_traces.jsonl").read_text().splitlines())}
        for qid, count in [("23", 10), ("42", 20)]:
            app.text_area[0].set_value(traces[qid]["query"])
            app.selectbox(key="trec_count").select(count)
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            result = app.session_state["trec_result"]
            for folder, key in [("bm25_control", "original_results"), ("expanded", "results")]:
                with (ROOT / f"results/bm25_rocchio/{folder}/rankings.tsv").open() as f:
                    expected = [r for r in csv.DictReader(f, delimiter="\t") if r["query_id"] == qid][:count]
                self.assertEqual(len(result[key]), count)
                self.assertEqual([r["document_id"] for r in result[key]], [r["document_id"] for r in expected])
                for actual, saved in zip(result[key], expected):
                    self.assertAlmostEqual(actual["score"], float(saved["score"]), places=12)
            trace = result["feedback_trace"]
            self.assertEqual(trace["feedback_ids"], traces[qid]["feedback_ids"])
            self.assertEqual([d["document_id"] for d in result["feedback_papers"]], traces[qid]["feedback_ids"])
            self.assertEqual([t["term"] for t in trace["added_terms"]], [t["term"] for t in traces[qid]["added_terms"]])
            for a,b in zip(trace["feedback_terms"], traces[qid]["feedback_terms"]):
                self.assertAlmostEqual(a["weight"], b["weight"], places=12)
            self.assertTrue(any(h.value == "Original BM25" for h in app.subheader))
            self.assertTrue(any(h.value == "BM25 + Rocchio-style feedback" for h in app.subheader))
        app.text_area[0].set_value("coronavirus transmission ventilation indoor air")
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        result = app.session_state["trec_result"]
        self.assertEqual(result["feedback_trace"]["query"], "coronavirus transmission ventilation indoor air")
        self.assertTrue(result["results"])
        app.text_area[0].set_value("zzzxxyyunknown")
        app.button[0].click().run()
        self.assertTrue(app.info)
        self.assertEqual(app.session_state["trec_result"]["results"], [])
        app.text_area[0].set_value("   ")
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertNotIn("trec_result", app.session_state)
        app.selectbox(key="trec_model").select("BM25 — exploratory")
        app.text_area[0].set_value(traces["23"]["query"])
        app.button[0].click().run()
        self.assertEqual(app.session_state["trec_result"]["model"], "bm25")
        self.assertNotIn("feedback_trace", app.session_state["trec_result"])
        self.assertEqual(len(app.exception), 0)

    def test_filtered_three_way_comparison_matches_saved_experiment(self):
        app = baseline_app(str(ROOT / "app_lab.py"), default_timeout=120).run()
        app.checkbox(key="compare_versions").check()
        self.assertEqual(app.selectbox(key="trec_model").value, "Original TF-IDF")
        app.selectbox(key="trec_model").select("Filtered Rocchio")
        traces = {r["query_id"]: r for r in map(json.loads, (ROOT / "results/rocchio_filtered/feedback_traces.jsonl").read_text().splitlines())}
        old_traces = {r["query_id"]: r for r in map(json.loads, (ROOT / "results/rocchio/feedback_traces.jsonl").read_text().splitlines())}
        for qid, count in [("33", 10), ("43", 20)]:
            app.text_area[0].set_value(traces[qid]["query"])
            app.selectbox(key="trec_count").select(count)
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            result = app.session_state["trec_result"]
            for name, key in [("baseline", "original_results"), ("rocchio", "comparison_rocchio_results"), ("filtered", "results")]:
                with (ROOT / f"results/rocchio_filtered/{name}/rankings.tsv").open() as f:
                    expected = [r for r in csv.DictReader(f, delimiter="\t") if r["query_id"] == qid][:count]
                self.assertEqual(len(result[key]), count)
                self.assertEqual([r["document_id"] for r in result[key]], [r["document_id"] for r in expected])
                for actual, saved in zip(result[key], expected):
                    self.assertAlmostEqual(actual["score"], float(saved["score"]), places=12)
            self.assertEqual(result["rocchio_trace"]["added_terms"], traces[qid]["added_terms"])
            self.assertEqual(result["comparison_rocchio_trace"]["added_terms"], old_traces[qid]["added_terms"])
            self.assertEqual([p["document_id"] for p in result["feedback_papers"]],
                             [p["document_id"] for p in traces[qid]["feedback_documents"]])
            self.assertEqual(result["rocchio_trace"]["filtered_feedback_terms"], traces[qid]["filtered_feedback_terms"])
            for title in ["Original TF-IDF", "Original Rocchio", "Filtered Rocchio"]:
                self.assertTrue(any(h.value == title for h in app.subheader))
            self.assertTrue(any("Excluded from feedback:" in m.value for m in app.markdown))
        app.text_area[0].set_value("zzzxxyyunknown")
        app.button[0].click().run()
        self.assertTrue(app.info)
        self.assertEqual(app.session_state["trec_result"]["results"], [])
        app.text_area[0].set_value("   ")
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertNotIn("trec_result", app.session_state)
        app.selectbox(key="trec_model").select("Original TF-IDF")
        app.text_area[0].set_value(traces["33"]["query"])
        app.button[0].click().run()
        self.assertEqual(app.session_state["trec_result"]["model"], "baseline")
        self.assertNotIn("comparison_rocchio_results", app.session_state["trec_result"])
        self.assertEqual(len(app.exception), 0)

    def test_rocchio_comparison_matches_saved_results_and_terms(self):
        app = baseline_app(str(ROOT / "app_lab.py"), default_timeout=120).run()
        app.checkbox(key="compare_versions").check()
        self.assertEqual(app.selectbox(key="trec_model").value, "Original TF-IDF")
        label = "Original TF-IDF + Rocchio — exploratory"
        traces = {r["query_id"]: r for r in map(json.loads, (ROOT / "results/rocchio/feedback_traces.jsonl").read_text().splitlines())}
        query = traces["43"]["query"]
        app.selectbox(key="trec_model").select(label)
        app.text_area[0].set_value(query)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        result = app.session_state["trec_result"]
        for folder, key in [("rocchio", "results"), ("baseline_control", "original_results")]:
            with (ROOT / f"results/rocchio/{folder}/rankings.tsv").open() as stream:
                expected = [r for r in csv.DictReader(stream, delimiter="\t") if r["query_id"] == "43"][:5]
            self.assertEqual([r["document_id"] for r in result[key]], [r["document_id"] for r in expected])
            for actual, saved in zip(result[key], expected):
                self.assertAlmostEqual(actual["score"], float(saved["score"]), places=12)
        self.assertEqual(result["rocchio_trace"]["added_terms"], traces["43"]["added_terms"])
        self.assertEqual([p["document_id"] for p in result["feedback_papers"]], [p["document_id"] for p in traces["43"]["feedback_documents"]])
        self.assertTrue(any("Added terms:" in m.value for m in app.markdown))
        self.assertTrue(any(h.value == "Original TF-IDF" for h in app.subheader))
        self.assertTrue(any(h.value == "TF-IDF + Rocchio" for h in app.subheader))
        app.selectbox(key="trec_count").select(10)
        app.button[0].click().run()
        result = app.session_state["trec_result"]
        self.assertEqual(len(result["results"]), 10)
        self.assertEqual(len(result["original_results"]), 10)
        app.text_area[0].set_value("zzzxxyyunknown")
        app.button[0].click().run()
        self.assertEqual(app.session_state["trec_result"]["results"], [])
        self.assertTrue(app.info)
        app.text_area[0].set_value("   ")
        app.button[0].click().run()
        self.assertNotIn("trec_result", app.session_state)
        self.assertTrue(app.warning)
        self.assertEqual(len(app.exception), 0)
        # Return to the original method without a second cached model or stale trace.
        app.selectbox(key="trec_model").select("Original TF-IDF")
        app.text_area[0].set_value(query)
        app.button[0].click().run()
        self.assertEqual(app.session_state["trec_result"]["model"], "baseline")
        self.assertNotIn("rocchio_trace", app.session_state["trec_result"])
        self.assertEqual(len(app.exception), 0)

    def test_remaining_saved_models(self):
        app = baseline_app(str(ROOT / "app_lab.py"), default_timeout=120).run()
        app.checkbox(key="compare_versions").check()
        query = "what are the benefits and risks of re-opening schools in the midst of the COVID-19 pandemic?"
        for label, name in [
            ("Log TF + stemming + stop-word filtering — exploratory", "stem_stopwords"),
            ("Log TF only — exploratory", "log_only"),
        ]:
            app.selectbox(key="trec_model").select(label)
            app.text_area[0].set_value(query)
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            with (ROOT / f"results/exploratory/{name}/rankings.tsv").open() as stream:
                expected = [r for r in csv.DictReader(stream, delimiter="\t") if r["query_id"] == "48"][:5]
            result = app.session_state["trec_result"]
            self.assertTrue(result["experimental"])
            self.assertEqual([r["document_id"] for r in result["results"]], [r["document_id"] for r in expected])
            for actual, saved in zip(result["results"], expected):
                self.assertAlmostEqual(actual["score"], float(saved["score"]), places=12)

    def test_saved_rankings_model_switching_and_input_states(self):
        app = baseline_app(str(ROOT / "app_lab.py"), default_timeout=120).run()
        app.checkbox(key="compare_versions").check()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.selectbox(key="trec_model").value, "Original TF-IDF")
        query = "what are the benefits and risks of re-opening schools in the midst of the COVID-19 pandemic?"
        for label, name, phase in [
            ("Original TF-IDF", "baseline", "evaluation"),
            ("BM25 — exploratory", "bm25", "exploratory"),
            ("Log TF + stemming (selected on SciFact)", "improved", "evaluation"),
        ]:
            app.selectbox(key="trec_model").select(label)
            app.text_area[0].set_value(query)
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            result = app.session_state["trec_result"]
            with (ROOT / f"results/{phase}/{name}/rankings.tsv").open() as stream:
                expected = [r for r in csv.DictReader(stream, delimiter="\t") if r["query_id"] == "48"][:5]
            self.assertEqual([r["document_id"] for r in result["results"]], [r["document_id"] for r in expected])
            for actual, old in zip(result["results"], expected):
                self.assertAlmostEqual(actual["score"], float(old["score"]), places=12)
            self.assertTrue(any(label in r.value for r in app.caption))
            score_name = "BM25 score" if name == "bm25" else "Cosine similarity"
            self.assertTrue(any(score_name in r.value for r in app.caption))
            first = result["results"][0]
            if first["text"]:
                self.assertTrue(any(first["text"] in r.value for r in app.markdown))
        app.selectbox(key="trec_count").select(10)
        app.button[0].click().run()
        self.assertEqual(len(app.session_state["trec_result"]["results"]), 10)
        app.text_area[0].set_value("zzzxxyyunknown")
        app.button[0].click().run()
        self.assertEqual(app.session_state["trec_result"]["results"], [])
        self.assertTrue(app.info)
        app.text_area[0].set_value("   ")
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertNotIn("trec_result", app.session_state)
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
