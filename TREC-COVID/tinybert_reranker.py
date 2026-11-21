"""Frozen TinyBERT cross-encoder; reorder an existing candidate set only."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from semantic_core import ROOT, sha


OUT=ROOT/'results/tinybert_rerank'


def document_id(doc):
    key=doc.get('_id') or doc.get('document_id')
    if not isinstance(key,str) or not key:
        raise ValueError('Candidate needs a nonempty original paper ID')
    return key


def rank_from_scores(documents,scores):
    values=np.asarray(scores)
    ids=[document_id(d) for d in documents]
    if values.shape!=(len(documents),) or not np.all(np.isfinite(values)):
        raise ValueError('Require one finite score per candidate')
    if len(set(ids))!=len(ids): raise ValueError('Duplicate candidate ID')
    order=sorted(range(len(ids)),key=lambda i:(-float(values[i]),ids[i]))
    # Negative/zero logits are valid; retain every candidate.
    return [dict(rank=rank,document_id=ids[i],score=float(values[i]),
        title=documents[i].get('title') or '',text=documents[i].get('text') or '',
        hybrid_rank=documents[i].get('rank'),hybrid_score=documents[i].get('score'))
        for rank,i in enumerate(order,1)]


class TinyBERTReranker:
    def __init__(self,spec_path=None):
        spec_path=Path(spec_path) if spec_path else OUT/'model_spec.json'
        self.spec=json.loads(spec_path.read_text())
        expected=dict(device='cpu',batch_size=16,precision='float32',max_pair_tokens=512,truncation='only_second')
        if self.spec['parameters']!=expected:
            raise ValueError('This frozen experiment requires the tested CPU/batch16 configuration')
        for name,h in self.spec['source_sha256'].items():
            if sha(ROOT.parent/name)!=h: raise ValueError('Frozen reranker implementation changed')
        path=ROOT/self.spec['model_path']
        for name,h in self.spec['model_files_sha256'].items():
            if sha(path/name)!=h: raise ValueError('Frozen TinyBERT weights/tokenizer changed')
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TOKENIZERS_PARALLELISM']='false'
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        torch.set_num_threads(4);torch.manual_seed(42)
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,
            trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa').eval().to(device='cpu',dtype=torch.float32)

    def rerank(self,query,documents):
        if not isinstance(query,str) or not query.strip(): raise ValueError('Enter a query')
        if not documents: return [],dict(candidates=0,truncated_ids=[],latency_ms=0.)
        ids=[document_id(d) for d in documents]
        if len(set(ids))!=len(ids): raise ValueError('Duplicate candidate ID')
        started=perf_counter()
        texts=[(d.get('title') or '')+'\n'+(d.get('text') or '') for d in documents]
        batch=self.spec['parameters']['batch_size']
        scores=[];lengths=[]
        for start in range(0,len(texts),batch):
            part=texts[start:start+batch]
            # Length accounting is part of reranker runtime, not hidden preprocessing.
            raw=self.tokenizer([query]*len(part),part,truncation=False,return_length=True,verbose=False)
            lengths.extend(raw['length'])
            encoded=self.tokenizer([query]*len(part),part,max_length=512,truncation='only_second',
                padding=True,return_tensors='pt').to('cpu')
            with self.torch.inference_mode():
                values=self.model(**encoded).logits.detach().cpu().numpy().reshape(-1)
            if len(values)!=len(part): raise ValueError('Expected one relevance logit per pair')
            scores.extend(map(float,values))
        ranked=rank_from_scores(documents,scores)
        trace=dict(candidates=len(ids),truncated_ids=[d for d,n in zip(ids,lengths) if n>512],
            pair_token_lengths=dict(zip(ids,map(int,lengths))),max_pair_tokens=512,
            truncation='only_second',device='cpu',batch_size=batch,score_kind='Raw TinyBERT logit; not a probability',
            latency_ms=(perf_counter()-started)*1000)
        return ranked,trace


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    payload=json.loads(Path(args.input).read_text())
    rows,trace=TinyBERTReranker().rerank(payload['query'],payload['candidates'])
    Path(args.output).write_text(json.dumps(dict(query=payload['query'],results=rows,trace=trace),indent=2)+'\n')
