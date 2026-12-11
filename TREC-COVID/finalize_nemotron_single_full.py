"""Finalize the completed study with resume integrity and request-level checks."""
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
import json

import numpy as np

from llm_consensus import validate
from openrouter_credentials import load_key,KEY_FILE
from run_nemotron_single_full import ROOT,OUT,MODEL,check_preserved


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (OUT/'completion.json').exists():raise FileExistsError('Study already finalized')
    report=json.loads((OUT/'comparison.json').read_text())
    if report['completed_queries']!=50 or not report['full50_comparison_complete']:
        raise ValueError('Cannot finalize an incomplete study')
    snapshot=json.loads((OUT/'resume_before_20261127.json').read_text())
    for name,digest in snapshot['immutable_file_hashes'].items():
        from pathlib import Path
        if sha(Path(name))!=digest:raise ValueError('One of the19 prior checkpoint artifacts changed')
    attempts=json.loads((OUT/'attempts.json').read_text())
    if attempts[:19]!=snapshot['prior_attempts']:raise ValueError('Prior19 attempts changed')
    new=attempts[19:]
    if any(int(a['query_id'])<20 for a in new):raise ValueError('A completed query was repeated')
    records=[json.loads(p.read_text()) for p in sorted((OUT/'queries').glob('*.json'),key=lambda f:int(f.stem))]
    if [r['query_id'] for r in records]!=[str(i) for i in range(1,51)]:raise ValueError('Query coverage differs')
    costs=[]
    for row in attempts:
        tag=row['query_id']+'_'+str(row['attempt'])
        body=json.loads((OUT/'payloads'/(tag+'.json')).read_text())
        response=json.loads((OUT/'responses'/(tag+'.json')).read_text())
        if body['model']!=MODEL or response['model']!=MODEL:raise ValueError('Model changed')
        if body['provider']['max_price']!={'prompt':0,'completion':0} or body['provider']['allow_fallbacks']:
            raise ValueError('Free-only policy differs')
        if body['response_format']['type']!='json_schema':raise ValueError('Schema mode changed')
        data=json.loads(body['messages'][1]['content'])
        if set(data)!={'query','papers'}:raise ValueError('Unexpected model input metadata')
        ids=[p['id'] for p in data['papers']]
        if len(ids)!=20 or len(set(ids))!=20:raise ValueError('Candidate fixture is invalid')
        try:validate(response,ids);valid=True
        except ValueError:valid=False
        if valid!=row['permutation_valid']:raise ValueError('Response validation differs')
        cost=response.get('usage',{}).get('cost')
        if cost is None or Decimal(str(cost))!=0:raise ValueError('Missing/nonzero reported cost')
        costs.append(cost)
    for r in records:
        group=[a for a in attempts if a['query_id']==r['query_id']]
        if len(group) not in (1,2) or [a['attempt'] for a in group]!=list(range(1,len(group)+1)):
            raise ValueError('Attempt limit/order differs')
        if len(group)==2 and group[0]['permutation_valid']:raise ValueError('Retried a valid first response')
        if r['fallback']!= (not group[-1]['permutation_valid']):raise ValueError('Fallback differs from final validation')
    check_preserved()
    #Credential is used only for local artifact-leak checks; never printed.
    key=load_key().encode()
    if KEY_FILE.stat().st_mode & 0o777!=0o600:raise ValueError('Private key permissions changed')
    if any(key in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Credential found in saved artifact')
    sessions={}
    for r in records:sessions.setdefault(r['session'],[]).append(r)
    timing=[]
    for sid,rows in sessions.items():
        session=json.loads((OUT/'sessions'/(sid+'.json')).read_text())
        timing.append(dict(session=sid,started_at_utc=session['started_at_utc'],queries=[r['query_id'] for r in rows],
            mean_baseline_seconds=float(np.mean([r['baseline_request_seconds'] for r in rows])),
            mean_llm_stage_seconds=float(np.mean([r['llm_stage_seconds'] for r in rows])),
            mean_complete_seconds=float(np.mean([r['complete_request_seconds'] for r in rows])),
            canonical_model=session['model_metadata'].get('canonical_slug')))
    (OUT/'session_comparison.json').write_text(json.dumps(timing,indent=2)+'\n')
    metrics=report['metrics'];latency=report['latency'];comparisons=report['comparison']
    ci=comparisons['exploratory_paired_bootstrap']['query_paired_percentile_95']
    examples=json.loads((OUT/'examples.json').read_text())['examples']
    lines=['# Full 50-query single-call Nemotron evaluation','',
        '**All50 queries completed.** The original19 query checkpoints and their requests/responses are byte-for-byte unchanged. Only queries20–50 were requested after resumption. No paid calls, live app changes or model replacement occurred.','',
        '## Fixed method','',
        'Current best pipeline: live multifield BM25 retrieval and PostgreSQL paper fetch → Ettin-68M → fixed75% Ettin /25% BM25 fusion. Nemotron then reorders only its top20 papers using original titles and available full abstracts. Keep ranks21–100 unchanged.','',
        'Fixed model: `nvidia/nemotron-3.5-super-vl:free`. One initial call per query; strict JSON schema plus application checks for complete unique ID membership; one corrective retry if output is invalid; original whole-query current-best ranking if the retry still fails. No output repair, query-dependent prompt, label-based selection, two-order fusion or extra stability calls in this run. No relevance judgments enter requests.','',
        '## Quality and paired live latency','',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean complete s | Median s | p95 s | Maximum s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method,timer,title in [('current_best','current_best_paired','Current best68M/BM25 fusion'),('nemotron_single','nemotron_complete','Current best + single-call Nemotron')]:
        m=metrics[method];t=latency[timer]
        lines.append(f"| {title} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} | {t['max_seconds']:.3f} |")
    lines += ['',f"Mean nDCG difference: **{comparisons['mean_ndcg_delta']:+.4f}**. Wins/ties/regressions: **{comparisons['wins']}/{comparisons['ties']}/{comparisons['regressions']}**. The exploratory paired-query95% bootstrap interval is [{ci[0]:+.4f}, {ci[1]:+.4f}]. Above0.90 reached: **{metrics['nemotron_single']['nDCG@10']>.9}**.",'',
        'Recall@100 is identical because all methods retain the same100-paper candidates. Every completed query remains in the mean, including any fallback. Metrics use supplied graded0/1/2 linear gain/log2 discount for nDCG, positive relevance>=1 for Recall/MRR, and unjudged zero credit without claiming scientific irrelevance. Existing ir_measures providers agree with direct arithmetic for every query.','',
        '## Reliability and cost','',
        f"Calls:{len(attempts)}; initial invalid outputs:{report['reliability']['initial_invalid']}; corrective retries:{report['reliability']['retried']}; recovered:{report['reliability']['recovered']}; fallbacks:{report['reliability']['fallbacks']}. All calls reported zero cost, total **$0**. This does not prove a zero future failure rate or stable free-provider availability.",'',
        '## Timing scope and sessions','',
        f"The added Nemotron stage averaged **{latency['added_llm_stage']['mean_seconds']:.3f}s**. Each complete time is actual elapsed time from live retrieval through API validation/retry/fallback, with a paired baseline measured through the same underlying search. These are not sums of old baseline and new API sessions. Preparation, administrative quota checks and browser rendering are excluded. Future API/provider waits can vary.",'',
        '| Session | UTC start | Completed query range | Baseline mean s | Added LLM mean s | Complete mean s |',
        '|---|---|---|---:|---:|---:|']
    for s in timing:
        lines.append(f"| {s['session']} | {s['started_at_utc']} | {s['queries'][0]}–{s['queries'][-1]} | {s['mean_baseline_seconds']:.3f} | {s['mean_llm_stage_seconds']:.3f} | {s['mean_complete_seconds']:.3f} |")
    lines += ['',
        'The free-quota split means machine/provider load differed across sessions. Use the matched baseline and per-session breakdown; do not attribute a slower current-best engine on one day to the LLM. No isolated attribution of device load, schema overhead or provider congestion was performed.','',
        '## Real gains and losses','',
        'Examples below were selected after evaluation to illustrate observed movements, not used to tune prompts or select outputs. Positions and supplied judgments explain metric differences, not internal model reasoning.','']
    for e in examples:
        a=e['metrics']['current_best']['nDCG@10'];b=e['metrics']['nemotron_single']['nDCG@10']
        lines += [f"### Query {e['query_id']}: {e['query']}",'',f"nDCG@10: {a:.4f} → {b:.4f} ({b-a:+.4f}).",'',
            '| Paper ID / title | Supplied grade | Previous rank | Nemotron rank |','|---|---|---:|---:|']
        for p in sorted(e['papers'],key=lambda p:min(p['ranks'].values())):
            title=p['title'].replace('|','/').replace('\n',' ')
            lines.append(f"| {p['document_id']} — {title} | {p['judgment']} | {p['ranks']['current_best']} | {p['ranks']['nemotron_single']} |")
        lines.append('')
    lines += ['## Limits and preservation','',
        'All50 topics have repeatedly been reused for exploration. Paired-query intervals are unadjusted for repeated experiments; shared-relevant-paper topics form one connected cluster, so a cluster interval is not estimable. This is not an independent final test or a guarantee of performance on fresh queries.','',
        'This full run evaluates only one fixed input order. The earlier pilot demonstrated order sensitivity; validation protects output membership, not relevance or order invariance. This experiment does not establish that position sensitivity has disappeared.','',
        'All protected existing files remain unchanged. The19 prior checkpoints, payloads and responses retained their original hashes; the prior19 attempt records were not altered and no new attempt targets a query below20. Request schemas, exact free-model identity, zero price cap, output validation and unchanged tail were independently checked. The key remains local, private and absent from artifacts. Full prompt payloads stay Git-ignored.','',
        'The existing app/defaults, country-search project, SciFact, indexes and saved search versions remain preserved. No new Streamlit option was enabled. Saved per-query checkpoints, raw responses, ranking TSVs, metrics, session timing and source/output hashes provide the reviewable result.','']
    text='\n'.join(lines)
    for a,b in [('All50','All 50'),('original19','original 19'),('queries20','queries 20'),('top20','top 20'),('same100','same 100'),('fixed75%','fixed 75%'),('/25%','/ 25%'),('paired-query95%','paired-query 95%'),('Above0.90','Above 0.90')]:text=text.replace(a,b)
    (OUT/'REPORT.md').write_text(text)
    verification=json.loads((OUT/'verification.json').read_text())
    verification.update(prior19_artifacts_hashes_unchanged=True,prior_attempts_unchanged=True,
        new_attempts_never_target_queries1to19=True,new_queries_requested=31,
        response_validation_rechecked=True,free_price_caps_and_costs_verified=True,
        credential_not_in_artifacts=True,private_key_permissions_verified=True)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (OUT/'final_source_manifest.json').write_text(json.dumps({str(p):sha(p) for p in [
        ROOT/'finalize_nemotron_single_full.py',ROOT/'run_nemotron_single_full.py',
        ROOT/'evaluate_nemotron_single_full.py',ROOT/'llm_consensus.py',OUT/'protocol.json']},indent=2)+'\n')
    (OUT/'completion.json').write_text(json.dumps(dict(status='complete',completed_at_utc=datetime.now(timezone.utc).isoformat(),
        queries=50,prior_queries_preserved=19,new_queries=31,reported_cost=0,
        streamlit_changed=False,full50_evaluation_complete=True,
        output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='completion.json'}),indent=2)+'\n')
    print('Finalized full50 study; preserved19 prior query artifacts; zero cost; app unchanged')


if __name__=='__main__':main()
