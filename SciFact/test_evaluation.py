"""Check cutoffs, aggregation and graded conventions against library providers."""

import math
import unittest

from evaluate import library_metrics, worked_example


class EvaluationChecks(unittest.TestCase):
    def test_worked_example(self):
        example = worked_example()
        self.assertAlmostEqual(example["library"]["nDCG@10"], (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3) + .5))
        self.assertAlmostEqual(example["library"]["Recall@100"], 2 / 3)
        self.assertEqual(example["library"]["RR@10"], .5)

    def test_first_relevant_at_eleven_and_missing_results(self):
        scores, average = library_metrics({"late": {"A": 1}, "empty": {"B": 1}},
                                         {"late": [f"U{i}" for i in range(10)] + ["A"], "empty": []})
        self.assertEqual(scores["late"], {"nDCG@10": 0., "Recall@100": 1., "RR@10": 0.})
        self.assertEqual(scores["empty"], {"nDCG@10": 0., "Recall@100": 0., "RR@10": 0.})
        self.assertEqual(average["Recall@100"], .5)

    def test_recall_cutoff_100_and_linear_graded_gain(self):
        for rank, recall in ((100, 1.), (101, 0.)):
            scores, _ = library_metrics({"q": {"A": 1}}, {"q": [f"U{i}" for i in range(rank - 1)] + ["A"]})
            self.assertEqual(scores["q"]["Recall@100"], recall)
        scores, _ = library_metrics({"q": {"A": 2, "B": 1}}, {"q": ["B", "A"]})
        self.assertAlmostEqual(scores["q"]["nDCG@10"], (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))

    def test_explicit_zero_and_unjudged_keep_their_positions(self):
        scores, _ = library_metrics({"q": {"A": 1, "Z": 0}}, {"q": ["unjudged", "Z", "A"]})
        self.assertAlmostEqual(scores["q"]["RR@10"], 1 / 3)
        self.assertEqual(scores["q"]["nDCG@10"], .5)


if __name__ == "__main__":
    unittest.main()
