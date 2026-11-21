import csv
import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent


class StreamlitChecks(unittest.TestCase):
    def test_bm25_feedback_matches_saved_rankings_and_accepts_new_queries(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        self.assertEqual(app.selectbox(key="trec_model").value, "Original TF-IDF")
        app.selectbox(key="trec_model").select("BM25 + Rocchio-style feedback — compare BM25")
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
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        self.assertEqual(app.selectbox(key="trec_model").value, "Original TF-IDF")
        app.selectbox(key="trec_model").select("Filtered Rocchio — compare all three")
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
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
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
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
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
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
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
