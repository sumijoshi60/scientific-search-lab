import csv
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent


class StreamlitChecks(unittest.TestCase):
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
