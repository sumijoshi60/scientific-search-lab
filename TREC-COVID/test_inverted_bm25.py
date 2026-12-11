"""Exact score accumulation, unknown words, repeated terms and ID tie-breaking."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from exploratory_models import BM25Ranker
from inverted_bm25 import InvertedBM25,write_postings

class PostingTests(unittest.TestCase):
    def test_scores_and_order_with_unknown_repeated_unicode_and_tied_terms(self):
        documents=[dict(_id=i,title=t,text='') for i,t in [
            ('z','mortality treatment café'),('a','mortality treatment café'),
            ('n','dexamethasone treatment'),('b','weather weather temperature'),('empty','')]]
        original=BM25Ranker(documents)
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'index';manifest=write_postings(original,folder)
            indexed=InvertedBM25.__new__(InvertedBM25)
            indexed.documents=documents;indexed.ids=original.ids;indexed.analyzer=original.analyzer
            indexed.vocabulary=json.loads((folder/'vocabulary.json').read_text())
            for name in ['offsets','rows','impacts']:setattr(indexed,name,np.load(folder/(name+'.npy')))
            for query in ['', 'zzzxxyyunknown', 'mortality', 'mortality mortality treatment',
                          'UNKNOWN mortality', 'CAFÉ café', 'weather temperature', '!!!', 'treatment mortality']:
                with self.subTest(query=query):
                    expected=original.bm25.get_scores(original.analyzer(query))
                    self.assertTrue(np.array_equal(indexed.get_scores(indexed.analyzer(query)),expected))
                    self.assertEqual(indexed.search(query,100),original.search(query,100))
            self.assertEqual(indexed.search('mortality',100)[0]['document_id'],'a')
            self.assertEqual(manifest['documents'],5)
            with self.assertRaises(FileExistsError):write_postings(original,folder)

if __name__=='__main__':unittest.main()
