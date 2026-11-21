"""Exercise the search form and rendered source text using Streamlit AppTest."""

import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent


class SearchScreenChecks(unittest.TestCase):
    def open_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_search_shows_ranked_papers_and_abstracts(self):
        preview = json.loads((ROOT / "results" / "search_preview.json").read_text())
        app = self.open_app()
        app.text_area[0].set_value(preview["query"])
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        result = app.session_state["search_result"]
        self.assertEqual(result["results"], preview["results"])
        captions = "\n".join(item.value for item in app.caption)
        titles = "\n".join(item.value for item in app.subheader)
        text = "\n".join(item.value for item in app.markdown)
        for paper in result["results"]:
            self.assertIn(paper["document_id"], captions)
            self.assertIn(f"{paper['score']:.4f}", captions)
            self.assertIn(paper["title"], titles)
            self.assertIn(paper["text"], text)
        app.selectbox[0].select(10)
        app.button[0].click().run()
        self.assertEqual(len(app.session_state["search_result"]["results"]), 10)
        self.assertEqual(len(app.exception), 0)
        # An empty submission clears the earlier result instead of showing stale papers.
        app.text_area[0].set_value("   ")
        app.button[0].click().run()
        self.assertEqual(len(app.warning), 1)
        self.assertNotIn("search_result", app.session_state)

    def test_unknown_query_shows_no_match_message(self):
        app = self.open_app()
        app.text_area[0].set_value("zzzxxyyunknown")
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["search_result"]["results"], [])
        self.assertTrue(any("No matching papers" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
