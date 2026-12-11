"""Two fixed context variants; reuse the pinned model and tested passage rule."""
from time import perf_counter

from ettin_reranker import EttinReranker
from resource_pilots.ettin_context.passages import split_abstract,aggregate

CONFIGS = {'whole1024':dict(pair_cap=1024,batch_size=4),
           'passages512':dict(pair_cap=512,batch_size=8)}


class EttinContextReranker:
    def __init__(self,configuration):
        if configuration not in CONFIGS:raise ValueError('Unknown context configuration')
        self.configuration = configuration
        self.config = CONFIGS[configuration]
        self.base = EttinReranker()
        self.model = self.base.model
        self.model.max_seq_length = self.config['pair_cap']
        self.max_width = 0
        self.observer = self.model.register_forward_pre_hook(self._observe)

    @property
    def memory(self):return self.base.memory

    def _observe(self,module,inputs):
        width = int(inputs[0]['input_ids'].shape[-1])
        if width>self.config['pair_cap']:raise ValueError('Unexpected context width')
        self.max_width = max(self.max_width,width)

    def rerank(self,query,documents):
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a query')
        ids = [d['document_id'] for d in documents]
        if len(ids)>100 or len(set(ids))!=len(ids):raise ValueError('Need at most100 unique papers')
        torch = self.base.torch
        torch.mps.synchronize()
        tick = perf_counter()
        pairs,owners,plans = [],[],{}
        for paper in documents:
            if self.configuration=='passages512':
                chunks = split_abstract(self.model.tokenizer,query,paper['title'],paper['text'],512,64,8)
            else:
                chunks = [dict(text=paper['title']+'\n'+paper['text'],start=0,end=len(paper['text']))]
            plans[paper['document_id']] = [dict(start=c['start'],end=c['end']) for c in chunks]
            for chunk in chunks:
                pairs.append((query,chunk['text']))
                owners.append(paper['document_id'])
        if len(pairs)>1200:raise ValueError('Context workload exceeds fixed resource limit')
        if pairs:
            with torch.inference_mode():
                values = self.model.predict(pairs,batch_size=self.config['batch_size'],
                    show_progress_bar=False,convert_to_numpy=True,activation_fn=torch.nn.Identity()).reshape(-1)
            torch.mps.synchronize()
        else:
            values = []
        ordered,scores = aggregate(ids,owners,values)
        lookup = {d['document_id']:d for d in documents}
        rows = [dict(document_id=d,rank=rank,score=scores[d],title=lookup[d]['title'],
                     text=lookup[d]['text'],hybrid_rank=lookup[d].get('rank'),
                     hybrid_score=lookup[d].get('score')) for rank,d in enumerate(ordered,1)]
        seconds = perf_counter()-tick
        self.base._memory()
        return rows,dict(seconds=seconds,pairs=len(pairs),candidates=len(ids),
            configuration=self.configuration,**self.config,
            max_observed_padded_tokens=self.max_width,passage_spans=plans,
            max_passages_per_paper=max(map(len,plans.values()),default=0))
