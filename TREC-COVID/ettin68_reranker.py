"""Separate 68M variant of the saved 32M implementation; same scoring/guards."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT/'resource_pilots/ettin68'


class Ettin68Reranker:
    def __init__(self):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
        manifest = json.loads((ASSETS/'model_manifest.json').read_text())
        if manifest['revision'] != 'd166fa88ddde3c42bc3ee92f7df476d941c8204a':
            raise ValueError('Unexpected model revision')
        for name,expected in manifest['files_sha256'].items():
            if hashlib.sha256((ASSETS/'model'/name).read_bytes()).hexdigest() != expected:
                raise ValueError('Pinned Ettin asset changed')
        import torch
        import transformers
        from sentence_transformers import CrossEncoder
        if transformers.__version__ != '5.7.0' or '.venv-ettin32/' not in transformers.__file__:
            raise ValueError('Use the tested isolated Ettin environment')
        if not torch.backends.mps.is_available():
            raise ValueError('Tested MPS device unavailable')
        torch.set_num_threads(4)
        torch.manual_seed(42)
        self.torch = torch
        self.memory = dict(peak_rss_bytes=0,observed_mps_current_peak_bytes=0,
                           observed_mps_driver_peak_bytes=0)
        self.model = CrossEncoder(str(ASSETS/'model'),device='mps',local_files_only=True,
            trust_remote_code=False,activation_fn=torch.nn.Identity(),
            model_kwargs=dict(dtype=torch.float32,attn_implementation='sdpa',use_safetensors=True))
        self.model.max_seq_length = 512
        self.model.eval()
        self.hook = self.model.register_forward_hook(self._memory)
        self._memory()

    def _memory(self,*unused):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != 'darwin':
            rss *= 1024
        self.memory['peak_rss_bytes'] = max(self.memory['peak_rss_bytes'],rss)
        self.memory['observed_mps_current_peak_bytes'] = max(
            self.memory['observed_mps_current_peak_bytes'],self.torch.mps.current_allocated_memory())
        self.memory['observed_mps_driver_peak_bytes'] = max(
            self.memory['observed_mps_driver_peak_bytes'],self.torch.mps.driver_allocated_memory())
        if max(self.memory['peak_rss_bytes'],self.memory['observed_mps_driver_peak_bytes']) > 2*2**30:
            raise MemoryError('Ettin worker exceeded the tested resource budget')

    def rerank(self,query,documents):
        if not isinstance(query,str) or not query.strip():
            raise ValueError('A nonempty query is required')
        ids = [d['document_id'] for d in documents]
        if len(ids)>100 or len(set(ids))!=len(ids):
            raise ValueError('Need at most 100 distinct candidates')
        self.torch.mps.synchronize()
        tick = perf_counter()
        if documents:
            pairs = [(query,d.get('title','')+'\n'+d.get('text','')) for d in documents]
            with self.torch.inference_mode():
                values = self.model.predict(pairs,batch_size=4,show_progress_bar=False,
                    convert_to_numpy=True,activation_fn=self.torch.nn.Identity()).reshape(-1)
            scores = [float(v) for v in values]
        else:
            scores = []
        self.torch.mps.synchronize()
        if len(scores)!=len(ids) or not all(math.isfinite(v) for v in scores):
            raise ValueError('Invalid Ettin scores')
        order = sorted(range(len(ids)),key=lambda i:(-scores[i],ids[i]))
        rows = [dict(document_id=ids[i],rank=rank,score=scores[i],
                     title=documents[i].get('title',''),text=documents[i].get('text',''),
                     hybrid_rank=documents[i].get('rank'),hybrid_score=documents[i].get('score'))
                for rank,i in enumerate(order,1)]
        seconds = perf_counter()-tick
        self._memory()
        return rows,dict(seconds=seconds,candidates=len(ids),device='mps',batch_size=4,
                         precision='float32',max_pair_tokens=512)
