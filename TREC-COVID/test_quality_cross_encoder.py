"""Optimized batching retains paper IDs and the original query/paper inputs."""
import unittest
import numpy as np
from quality_cross_encoder import MiniLM


class MiniLMChecks(unittest.TestCase):
    def test_duplicate_inputs_retained_and_reference_scores_agree(self):
        model=MiniLM('cpu');query='What is scientific retrieval?'
        docs=[dict(document_id='Z',title='Scientific retrieval',text='Research papers about search.',rank=1,score=1.),
              dict(document_id='A',title='Scientific retrieval',text='Research papers about search.',rank=2,score=.9),
              dict(document_id='B',title='A long study',text='Scientific research publications. '*600,rank=3,score=.8),
              dict(document_id='C',title='An unrelated title',text='',rank=4,score=.7)]
        rows,trace=model.rerank(query,docs)
        self.assertEqual({r['document_id'] for r in rows},{d['document_id'] for d in docs})
        self.assertEqual(trace['unique_texts'],3)
        scores={r['document_id']:r['score'] for r in rows}
        self.assertEqual(scores['A'],scores['Z'])
        order=[r['document_id'] for r in rows]
        self.assertLess(order.index('A'),order.index('Z'))
        encoded=model.tokenizer([query]*len(docs),[d['title']+'\n'+d['text'] for d in docs],
            max_length=512,truncation='only_second',padding=True,return_tensors='pt')
        with model.torch.inference_mode():reference=model.model(**encoded).logits.detach().cpu().numpy().reshape(-1)
        np.testing.assert_allclose([scores[d['document_id']] for d in docs],reference,rtol=1e-5,atol=1e-4)
        with self.assertRaises(ValueError):model.rerank(' ',docs)


if __name__=='__main__':unittest.main()
