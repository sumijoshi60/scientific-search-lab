"""Separate pinned MiniLM reranker; frozen TinyBERT remains unchanged."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from semantic_core import ROOT,sha
from tinybert_reranker import rank_from_scores

HERE=ROOT/'resource_pilots/cross_encoder_minilm'


class MiniLM:
    def __init__(self,device='cpu',batch_size=16):
        manifest=json.loads((HERE/'model_manifest.json').read_text())
        for n,h in manifest['files_sha256'].items():
            if sha(HERE/'model'/n)!=h:raise ValueError('Pinned MiniLM asset changed')
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        torch.set_num_threads(4);torch.manual_seed(42)
        self.torch=torch;self.device=device;self.batch_size=batch_size
        if device=='mps' and not torch.backends.mps.is_available():raise ValueError('MPS unavailable')
        self.tokenizer=AutoTokenizer.from_pretrained(HERE/'model',local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(HERE/'model',local_files_only=True,
            trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa').eval().to(device=device,dtype=torch.float32)

    def rerank(self,query,documents):
        if not query.strip():raise ValueError('A query is required')
        tick=perf_counter()
        texts=[d['title']+'\n'+d['text'] for d in documents]
        unique=list(dict.fromkeys(texts))
        if not unique:return [],dict(seconds=0.,candidates=0,unique_texts=0,device=self.device,batch_size=self.batch_size)
        tokens=self.tokenizer([query]*len(unique),unique,max_length=512,truncation='only_second',padding=False)
        order=sorted(range(len(unique)),key=lambda i:(-len(tokens['input_ids'][i]),i))
        unique_scores=np.zeros(len(unique),dtype=np.float64)
        for start in range(0,len(order),self.batch_size):
            indices=order[start:start+self.batch_size]
            batch=[{key:values[i] for key,values in tokens.items()} for i in indices]
            encoded=self.tokenizer.pad(batch,padding=True,return_tensors='pt').to(self.device)
            with self.torch.inference_mode():values=self.model(**encoded).logits.detach().cpu().numpy().reshape(-1)
            if len(values)!=len(indices) or not np.all(np.isfinite(values)):raise ValueError('Invalid reranker scores')
            unique_scores[indices]=values
        lookup=dict(zip(unique,unique_scores));scores=[lookup[text] for text in texts]
        rows=rank_from_scores(documents,scores)
        return rows,dict(seconds=perf_counter()-tick,candidates=len(documents),unique_texts=len(unique),
                         device=self.device,batch_size=self.batch_size)
