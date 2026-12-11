"""Inspect the exact saved MiniLM input boundary without running inference."""
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'results/ndcg_improvement'


def main():
    payload = json.loads((RUN/'candidate_pools.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT/'resource_pilots/cross_encoder_minilm/model', local_files_only=True,
        trust_remote_code=False)
    papers = payload['papers']
    ids = list(papers)
    texts = [papers[d]['title']+'\n'+papers[d]['text'] for d in ids]
    # Suppress a length warning: full lengths are intentional diagnostics only.
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False,
                        verbose=False)['input_ids']
    lengths = dict(zip(ids, map(len, encoded)))
    by_id = dict(zip(ids, encoded))
    summary = json.loads((RUN/'error_inspection/summary.json').read_text())
    selected = set(summary['selected_queries'])
    observations = {}
    for q, pairs in payload['pools']['new_lexical100'].items():
        query_len = len(tokenizer(payload['queries'][q], add_special_tokens=False)['input_ids'])
        budget = 512-query_len-tokenizer.num_special_tokens_to_add(pair=True)
        observations[q] = {}
        for d, _ in pairs:
            length = lengths[d]
            row = dict(document_tokens=length, document_budget=budget,
                       truncated=length > budget, removed_tokens=max(0, length-budget),
                       empty_abstract=not papers[d]['text'].strip())
            if q in selected and length > budget:
                # These are observable omitted tokens, not a causal explanation.
                row['removed_text'] = tokenizer.decode(by_id[d][budget:])
                row['retained_tail'] = tokenizer.decode(by_id[d][max(0,budget-80):budget])
            observations[q][d] = row
    out = RUN/'error_inspection/tokenization.json'
    out.write_text(json.dumps(dict(
        model='cross-encoder/ms-marco-MiniLM-L6-v2', max_pair_tokens=512,
        policy='Exact existing only_second truncation: query preserved, document tail removed',
        queries=observations, note='Tokenization only; no new inference, weights, rankings or model changes'), indent=2)+'\n')
    total = sum(len(d) for d in observations.values())
    truncated = sum(r['truncated'] for d in observations.values() for r in d.values())
    print(json.dumps(dict(candidate_pairs=total, truncated_pairs=truncated,
                          percent=100*truncated/total), indent=2))


if __name__ == '__main__':
    main()
