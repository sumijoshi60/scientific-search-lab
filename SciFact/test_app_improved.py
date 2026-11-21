"""Verify improved-default search and switching to the protected original baseline."""

import csv
import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent


class ImprovedScreenChecks(unittest.TestCase):
    def test_improved_query_and_switch_to_original(self):
        query = "Approximately 250,000 people are infected with human T-cell lymphotropic virus type 1 in the United Kingdom."
        app = AppTest.from_file(str(ROOT / "app_improved.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.selectbox(key="search_version").value, "Improved — log TF + stemming")
        app.text_area[0].set_value(query)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        result = app.session_state["search_result"]
        self.assertEqual(result["results"][0]["document_id"], "24512064")
        with (ROOT / "results/experiments/tfidf_log_stemming/rankings.tsv").open() as stream:
            expected = [r for r in csv.DictReader(stream, delimiter="\t") if r["query_id"] == "126"][:5]
        self.assertEqual([r["document_id"] for r in result["results"]], [r["document_id"] for r in expected])
        for actual, saved in zip(result["results"], expected):
            self.assertAlmostEqual(actual["score"], float(saved["score"]), places=12)
        self.assertTrue(any("24512064" in r.value for r in app.caption))
        self.assertTrue(any(result["results"][0]["text"] in r.value for r in app.markdown))
        # Same form, same query, original engine; no baseline file replacement.
        app.selectbox(key="search_version").select("Original baseline")
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["search_result"]["display_model"], "Original baseline")
        with (ROOT / "results/runs/scifact_tfidf_baseline_dev/rankings.tsv").open() as stream:
            expected_base = [r for r in csv.DictReader(stream, delimiter="\t") if r["query_id"] == "126"][:5]
        self.assertEqual([r["document_id"] for r in app.session_state["search_result"]["results"]], [r["document_id"] for r in expected_base])

    def test_blank_unknown_and_result_count(self):
        app = AppTest.from_file(str(ROOT / "app_improved.py"), default_timeout=30).run()
        app.text_area[0].set_value("diffusion imaging newborn brain")
        app.selectbox(key="result_count").select(10)
        app.button[0].click().run()
        self.assertEqual(len(app.session_state["search_result"]["results"]), 10)
        app.text_area[0].set_value("zzzxxyyunknown")
        app.button[0].click().run()
        self.assertEqual(app.session_state["search_result"]["results"], [])
        self.assertTrue(any("No matching papers" in r.value for r in app.info))
        app.text_area[0].set_value("   ")
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertNotIn("search_result", app.session_state)
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
