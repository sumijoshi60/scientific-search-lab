import math
from pathlib import Path
import unittest

from transformers import AutoTokenizer
from passages import split_abstract,pair_length,aggregate


class PassageChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.tokenizer = AutoTokenizer.from_pretrained(
            root/'resource_pilots/ettin32/model',local_files_only=True,trust_remote_code=False)

    def test_long_unicode_text_complete_and_bounded(self):
        title = 'Mask effectiveness'
        query = 'Which mask is effective?'
        text = (' Findings: N95 masks, naïve comparisons, α/β measures and 🧪 tests. '*70
                +' FINAL CONCLUSION: use the complete evidence. ')
        chunks = split_abstract(self.tokenizer,query,title,text,cap=128,overlap=16)
        self.assertGreater(len(chunks),1)
        covered = [False]*len(text)
        for chunk in chunks:
            self.assertEqual(chunk['text'],title+'\n'+text[chunk['start']:chunk['end']])
            self.assertLessEqual(pair_length(self.tokenizer,query,chunk['text']),128)
            covered[chunk['start']:chunk['end']] = [True]*(chunk['end']-chunk['start'])
        self.assertTrue(all(covered))
        self.assertIn('FINAL CONCLUSION',chunks[-1]['text'])

    def test_short_empty_and_oversized_title(self):
        self.assertEqual(split_abstract(self.tokenizer,'query','title',''),
                         [dict(text='title\n',start=0,end=0)])
        text = 'A short abstract.'
        self.assertEqual(split_abstract(self.tokenizer,'query','title',text)[0]['text'],'title\n'+text)
        with self.assertRaises(ValueError):
            split_abstract(self.tokenizer,'query','lengthy title '*200,'text',cap=128)

    def test_max_aggregation_one_result_per_original_id(self):
        ids,scores = aggregate(['A','B'],['A','A','B'],[-9,-2,-2])
        self.assertEqual(ids,['A','B'])
        self.assertEqual(scores,{'A':-2.,'B':-2.})
        with self.assertRaises(ValueError):aggregate(['A','B'],['A'],[1])
        with self.assertRaises(ValueError):aggregate(['A'],['A'],[math.nan])


if __name__=='__main__':unittest.main()
