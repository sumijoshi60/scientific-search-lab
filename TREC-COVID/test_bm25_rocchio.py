import unittest
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from bm25_rocchio import feedback_weights, weighted_search


class Vectorizer:
    def build_analyzer(self):
        return lambda q:q.split()

    def get_feature_names_out(self):
        return np.array(["vaccine","the","s","trials"])


class TermScores:
    def get_scores(self, terms):
        values={"vaccine":np.array([2.,1.]),"trials":np.array([0.,10.])}
        return sum((values.get(t,np.zeros(2)) for t in terms), np.zeros(2))


class BM25FeedbackChecks(unittest.TestCase):
    def setUp(self):
        self.tfidf=SimpleNamespace(vectorizer=Vectorizer(),ids=["A"],
                                   matrix=sparse.csr_matrix([[.5,.5,.5,.5]]))
        self.bm25=SimpleNamespace(analyzer=lambda q:q.split(),bm25=TermScores(),ids=["A","B"],
                                  documents=[dict(title=d,text="") for d in ["A","B"]])

    def test_filtered_feedback_budget_and_unchanged_matrix(self):
        before=self.tfidf.matrix.copy()
        trace=feedback_weights(self.tfidf,"vaccine the",["A"],{"the"}, beta=.2)
        self.assertEqual([x["term"] for x in trace["added_terms"]],["trials"])
        self.assertEqual(set(trace["filtered_feedback_terms"]),{"the","s"})
        self.assertAlmostEqual(sum(t["weight"] for t in trace["feedback_terms"]), .4)
        self.assertEqual((before != self.tfidf.matrix).nnz,0)
        # .2 each for vaccine/trials: A=2+.4, B=1+.2+2.
        rows=weighted_search(self.bm25,"vaccine the",trace)
        self.assertEqual([r["document_id"] for r in rows],["B","A"])
        np.testing.assert_allclose([r["score"] for r in rows],[3.2,2.4])

    def test_zero_feedback_exact_baseline_and_empty(self):
        trace=feedback_weights(self.tfidf,"vaccine vaccine",["A"],set(), beta=0)
        self.assertEqual([r["score"] for r in weighted_search(self.bm25,"vaccine vaccine",trace)],[4.,2.])
        trace=feedback_weights(self.tfidf,"",[],set())
        self.assertEqual(weighted_search(self.bm25,"",trace),[])
        trace=feedback_weights(self.tfidf,"vaccine",[],set())
        self.assertEqual([r["score"] for r in weighted_search(self.bm25,"vaccine",trace)],[2.,1.])

    def test_query_alignment_and_invalid_weights(self):
        trace=feedback_weights(self.tfidf,"vaccine",["A"],set())
        with self.assertRaises(ValueError):
            weighted_search(self.bm25,"trials",trace)
        with self.assertRaises(ValueError):
            feedback_weights(self.tfidf,"vaccine",["A","A"],set())
        for beta in [-1,float('nan')]:
            with self.assertRaises(ValueError):
                feedback_weights(self.tfidf,"vaccine",["A"],set(),beta=beta)


if __name__=="__main__":
    unittest.main()
