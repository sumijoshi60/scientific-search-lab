import unittest

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluation_support import library_metrics, paired
from exploratory_models import BM25Ranker, StopwordFiltered
from tfidf_pipeline import TfidfPipeline, stem_tokens


class EvaluationSetupChecks(unittest.TestCase):
    def test_graded_gain_cutoff_and_unjudged_positions(self):
        scores, _ = library_metrics({"q": {"A": 2, "B": 1}}, {"q": ["unjudged", "B", "A"]})
        self.assertEqual(scores["q"]["RR@10"], .5)
        self.assertEqual(scores["q"]["Recall@100"], 1)
        expected = (1 / np.log2(3) + 2 / np.log2(4)) / (2 + 1 / np.log2(3))
        self.assertAlmostEqual(scores["q"]["nDCG@10"], expected)

    def test_single_cluster_has_no_misleading_degenerate_interval(self):
        result = paired([.1, .2], [[0, 1]])
        self.assertIsNone(result["shared_paper_cluster_percentile_95"])

    def test_streamed_bm25_equals_library_list_input(self):
        docs = [dict(_id="a", title="virus", text="climate"), dict(_id="b", title="cell", text=""), dict(_id="c", title="", text="")]
        model = BM25Ranker(docs)
        direct = BM25Okapi([model.analyzer(d["title"] + "\n" + d["text"]) for d in docs])
        np.testing.assert_array_equal(model.bm25.get_scores(["climate"]), direct.get_scores(["climate"]))

    def test_filtered_matrix_equals_fresh_filter_before_weighting(self):
        docs = [dict(_id="a", title="the virus", text="not cells"), dict(_id="b", title="a cell", text="the virus virus"), dict(_id="c", title="", text="")]
        model = StopwordFiltered(TfidfPipeline(docs, "improved"))
        removed = set(model.removed_stems)
        self.assertNotIn("not", removed)
        fresh = TfidfVectorizer(analyzer=lambda text: [t for t in stem_tokens(text) if t not in removed], sublinear_tf=True)
        matrix = fresh.fit_transform(d["title"] + "\n" + d["text"] for d in docs)
        for term, column in fresh.vocabulary_.items():
            np.testing.assert_allclose(matrix[:, column].toarray(), model.matrix[:, model.vectorizer.vocabulary_[term]].toarray(), atol=1e-12)

    def test_all_stopword_document_and_query_become_truly_empty(self):
        docs = [dict(_id="stop", title="the and", text=""), dict(_id="keep", title="virus", text="not")]
        model = StopwordFiltered(TfidfPipeline(docs,"improved"))
        self.assertEqual(model.matrix[0].nnz,0)
        self.assertEqual(model.search("the and"),[])
        self.assertEqual([r["document_id"] for r in model.search("not")],["keep"])


if __name__ == "__main__":
    unittest.main()
