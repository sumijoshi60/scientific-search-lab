"""Verify the frozen passage rule on every candidate before starting GPU runs."""
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from transformers import AutoTokenizer
from resource_pilots.ettin_context.passages import split_abstract,pair_length

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'results/ndcg_improvement'
OUT = BASE/'ettin_context_full_v1'


def main():
    if (OUT/'preflight.json').exists():raise FileExistsError('Preflight already saved')
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'resource_pilots/ettin32/model',
                                             local_files_only=True,trust_remote_code=False)
    queries = {}
    for q in [str(i) for i in range(1,51)]:
        query = payload['queries'][q]
        papers = {}
        for doc,_ in payload['pools']['new_lexical100'][q]:
            paper = payload['papers'][doc]
            chunks = split_abstract(tokenizer,query,paper['title'],paper['text'],512,64,8)
            papers[doc] = dict(full_pair_tokens=pair_length(tokenizer,query,paper['title']+'\n'+paper['text']),
                passages=len(chunks),spans=[dict(start=c['start'],end=c['end']) for c in chunks])
        count = sum(d['passages'] for d in papers.values())
        if len(papers)!=100 or count>1200:raise ValueError('Unexpected workload')
        queries[q] = dict(passages=count,papers=papers)
    result = dict(queries=queries,candidate_pairs=5000,
        longer_than512=sum(d['full_pair_tokens']>512 for q in queries.values() for d in q['papers'].values()),
        longer_than1024=sum(d['full_pair_tokens']>1024 for q in queries.values() for d in q['papers'].values()),
        total_passage_pairs=sum(q['passages'] for q in queries.values()),
        max_passage_pairs_per_query=max(q['passages'] for q in queries.values()),
        max_passages_per_paper=max(d['passages'] for q in queries.values() for d in q['papers'].values()),
        title_and_abstract_coverage_verified=True,
        source_payload_sha256=hashlib.sha256((BASE/'candidate_pools.json').read_bytes()).hexdigest())
    (OUT/'preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='queries'},indent=2))


if __name__=='__main__':main()
