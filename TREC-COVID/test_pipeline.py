import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from tfidf_pipeline import TfidfPipeline


class PipelineChecks(unittest.TestCase):
    def test_missing_text_retained_and_empty_paper_gets_zero_vector(self):
        docs = [dict(_id="title", title="virus climate", text=""),
                dict(_id="abstract", title="", text="virus temperature"),
                dict(_id="empty", title="", text="")]
        for name in ("baseline", "improved"):
            model = TfidfPipeline(docs, name)
            self.assertEqual(model.ids, ["title", "abstract", "empty"])
            self.assertEqual(model.matrix[2].nnz, 0)
            self.assertEqual([r["document_id"] for r in model.search("climate")], ["title"])
            self.assertEqual([r["document_id"] for r in model.search("temperature")], ["abstract"])
            self.assertEqual(model.search(""), [])
            self.assertEqual(model.search("zzzxxyyunknown"), [])

    def test_duplicate_ids_and_alignment_corruption_rejected(self):
        with self.assertRaises(ValueError):
            TfidfPipeline([dict(_id="same", title="a", text=""), dict(_id="same", title="b", text="")], "baseline")
        model = TfidfPipeline([dict(_id="a", title="cell", text=""), dict(_id="b", title="virus", text="")], "baseline")
        model.ids.reverse()
        with self.assertRaises(ValueError):
            model.validate()

    def test_save_reload_preserves_ids_scores_and_tie_order(self):
        docs = [dict(_id="b", title="cell virus", text=""), dict(_id="a", title="cell virus", text="")]
        for name in ("baseline", "improved"):
            model = TfidfPipeline(docs, name)
            expected = model.search("cell")
            self.assertEqual([r["document_id"] for r in expected], ["a", "b"])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.joblib"
                joblib.dump(model, path)
                restored = joblib.load(path)
                self.assertEqual(restored.search("cell"), expected)
                np.testing.assert_array_equal(restored.matrix.indptr, model.matrix.indptr)


if __name__ == "__main__":
    unittest.main()
