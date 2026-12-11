"""Independent arithmetic and input behavior for the new experimental ranker."""
from collections import Counter
import math
import unittest

import numpy as np
from quality_lexical import analyze,fit_counts,Field,FieldSearch


class FieldBM25Checks(unittest.TestCase):
    def test_scores_match_independent_document_arithmetic(self):
        texts=['virus virus treatment','virus therapy','unrelated study','']
        v,c,l=fit_counts(texts);field=Field(v,c,l,.9,.4);actual=field.scores('virus treatment')
        tokens=[Counter(analyze(t)) for t in texts];lengths=[sum(t.values()) for t in tokens]
        n=sum(x>0 for x in lengths);average=sum(lengths)/n
        expected=[]
        for d,length in zip(tokens,lengths):
            total=0
            for term in analyze('virus treatment'):
                df=sum(term in x for x in tokens);tf=d[term]
                total+=math.log(1+(n-df+.5)/(df+.5))*tf*1.9/(tf+.9*(.6+.4*length/average))
            expected.append(total)
        np.testing.assert_allclose(actual,expected,rtol=1e-14)

    def test_repeats_unknowns_ties_and_negative_words(self):
        v,c,l=fit_counts(['virus','virus','other']);field=Field(v,c,l,1.2,.75)
        model=FieldSearch(['B','A','C'],[(1,field)])
        self.assertEqual([d for d,s in model.search('virus')],['A','B'])
        self.assertEqual(model.search('zzzxxyyunknown'),[])
        np.testing.assert_array_equal(field.scores('virus virus'),2*field.scores('virus'))
        self.assertIn('not',analyze('not effective'))


if __name__=='__main__':unittest.main()
