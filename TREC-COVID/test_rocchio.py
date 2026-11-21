import unittest
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from rocchio import RocchioRanker


class ToyVectorizer:
    def get_feature_names_out(self):
        return np.array(["schools", "students", "classrooms", "funding"])

    def transform(self, queries):
        return sparse.csr_matrix([[1, 0, 0, 0] if q == "schools" else [0, 0, 0, 0] for q in queries], dtype=float)


def toy():
    return SimpleNamespace(vectorizer=ToyVectorizer(),
        matrix=sparse.csr_matrix([[.8,.6,0,0],[.6,0,.64,.48],[0,.6,.8,0],[0,0,0,1]]),
        ids=["A","B","C","D"], documents=[dict(_id=x,title=x,text="") for x in "ABCD"])


class RocchioChecks(unittest.TestCase):
    def test_hand_calculation_and_added_result(self):
        base=toy(); original=base.matrix.copy()
        ranker=RocchioRanker(base,feedback_documents=2,expansion_terms=2,beta=.5)
        vector,trace=ranker.expand("schools")
        expected=np.array([1.35,.15,.16,0]);expected/=np.linalg.norm(expected)
        np.testing.assert_allclose(vector.toarray()[0],expected,atol=1e-12)
        self.assertEqual([t["term"] for t in trace["added_terms"]],["classrooms","students"])
        self.assertEqual([d["document_id"] for d in trace["feedback_documents"]],["A","B"])
        rows=ranker.search("schools")
        self.assertEqual([r["document_id"] for r in rows],["A","B","C"])
        self.assertAlmostEqual(rows[2]["score"],.159391819630371)
        self.assertEqual((original!=base.matrix).nnz,0)

    def test_no_known_terms_and_disabled_feedback(self):
        base=toy()
        self.assertEqual(RocchioRanker(base).search("unknown"),[])
        self.assertEqual(RocchioRanker(base).search(""),[])
        rows,trace=RocchioRanker(base,beta=0).search_with_trace("schools")
        self.assertEqual([r["score"] for r in rows],[.8,.6])
        self.assertEqual(trace["added_terms"],[])
        self.assertEqual(trace["status"],"feedback_disabled")

    def test_term_and_document_limits_and_ties(self):
        base=toy();base.matrix=sparse.csr_matrix([[.8,.6,0,0],[.8,0,.6,0],[0,.6,.8,0],[0,0,0,1]])
        base.ids=["B","A","C","D"]
        ranker=RocchioRanker(base,feedback_documents=2,expansion_terms=1)
        _,trace=ranker.expand("schools")
        self.assertEqual([d["document_id"] for d in trace["feedback_documents"]],["A","B"])
        self.assertEqual([t["term"] for t in trace["added_terms"]],["classrooms"])
        self.assertEqual(len(trace["added_terms"]),1)
        self.assertTrue(sparse.issparse(ranker.expand("schools")[0]))

    def test_preserve_original_and_zero_new_term_limit(self):
        vector,trace=RocchioRanker(toy(),expansion_terms=0).expand("schools")
        self.assertEqual(trace["added_terms"],[])
        np.testing.assert_array_equal(vector.toarray(),[[1,0,0,0]])
        for kwargs in [dict(alpha=0),dict(beta=-1),dict(beta=float("nan")),dict(feedback_documents=0),dict(expansion_terms=-1)]:
            with self.assertRaises(ValueError):RocchioRanker(toy(),**kwargs)


if __name__=="__main__":unittest.main()
