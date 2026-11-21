"""Checks that batch selection protects held-out queries and saved rankings are valid."""

import unittest

from save_development_rankings import ranking_rows, select_development_queries


class DevelopmentRankingChecks(unittest.TestCase):
    def test_only_development_queries_selected(self):
        records = [{"_id": str(key), "text": f"query {key}"} for key in (1, 2, 3, 10)]
        split = dict(development=["10", "1"], final=["2"], set_aside=["3"])
        selected = select_development_queries(records, split)
        self.assertEqual([r["query_id"] for r in selected], ["1", "10"])
        split["development"].append("2")
        with self.assertRaises(ValueError):
            select_development_queries(records, split)

    def test_missing_and_duplicate_query_records_rejected(self):
        split = dict(development=["1"], final=["2"], set_aside=[])
        with self.assertRaises(ValueError):
            select_development_queries([dict(_id="1", text="a")], split)
        with self.assertRaises(ValueError):
            select_development_queries([dict(_id="1", text="a"), dict(_id="1", text="b")], split)

    def test_short_duplicate_or_misordered_results_rejected(self):
        result = dict(results=[dict(document_id="a", rank=1, score=.8), dict(document_id="b", rank=2, score=.5)])
        self.assertEqual(ranking_rows("1", result, {"a", "b"}, 2), [("1", "a", 1, .8), ("1", "b", 2, .5)])
        with self.assertRaises(ValueError):
            ranking_rows("1", result, {"a", "b"}, 100)
        result["results"][1]["document_id"] = "a"
        with self.assertRaises(ValueError):
            ranking_rows("1", result, {"a", "b"}, 2)
        result["results"][1].update(document_id="b", score=.9)
        with self.assertRaises(ValueError):
            ranking_rows("1", result, {"a", "b"}, 2)


if __name__ == "__main__":
    unittest.main()
