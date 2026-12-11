"""Create the human-readable report from completed, verified experiment outputs."""
import hashlib
import json
from datetime import datetime,timezone

from run_ettin68_full import ROOT,OUT


NAMES = {'ettin32':'Ettin-32M','ettin32_fusion75':'75% Ettin-32M / 25% BM25',
         'ettin68':'Ettin-68M','ettin68_fusion75':'75% Ettin-68M / 25% BM25'}


def main():
    result = json.loads((OUT/'comparison.json').read_text())
    verified = json.loads((OUT/'verification.json').read_text())
    examples = json.loads((OUT/'examples.json').read_text())['examples']
    methods = result['methods']
    lines = ['# Ettin-68M and fixed BM25 fusion: full50 comparison','',
        'All50 original TREC-COVID queries were run through live BM25 retrieval, PostgreSQL paper lookup and an isolated neural worker. This is an exploratory comparison on repeatedly reused topics, not an independent final test. Existing Streamlit options and all prior versions remain saved and unchanged.','',
        '## What changed','',
        'The new version uses the pinned Ettin-68M reranker instead of Ettin-32M. Both see the same BM25 top100 papers and title/abstract text, capped at512 tokens. The tested68M uses MPS GPU batch4; current32M uses its existing batch8. Both use float32 SDPA and four CPU threads. No model training, query-specific rules, new fusion-weight tuning, package upgrades or candidate expansion.','',
        'The fusion is rank fusion, not a weighted average of raw model scores: paper scores are proportional to 0.75/(60+neural rank) + 0.25/(60+BM25 rank). The saved implementation multiplies this expression by2, which leaves its order unchanged. It gives the neural order three times the influence of BM25 while allowing a strong lexical match to move up.','',
        '## Quality and latency','',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean request s | Median s | p95 s |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in methods.items():
        m,t=r['metrics'],r['complete_request_latency']
        lines.append(f"| {NAMES[name]} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} |")
    lines += ['',f"Observed highest nDCG@10: **{NAMES[result['best_observed']]}**. Above0.90 reached: **{result['target_above_0_90_reached']}**.",'',
        'The68M fusion improves the observed nDCG average from0.8180 to0.8336 versus current32M fusion (+0.0157, about1.9% relative), at6.386 versus2.422 seconds mean request time (about2.64 times as long). Its MRR improvement is very small (0.9500 to0.9517).68M standalone improves nDCG over32M standalone, but leaves average MRR unchanged. Neither model meets the1.5-second target in this session.','',
        'Recommendation: retain current32M for the faster interactive option and save68M fusion as the highest-scoring experiment. The modest average quality gain, query regressions and interval crossing zero do not justify automatically replacing the app default. Fusion beats68M standalone on average but wins only14 topics while regressing20 (16ties): a few larger gains outweigh more numerous smaller losses.','',
        'All four methods retain the same100 papers per query, so Recall@100 must be equal. A better reranker changes their positions rather than recovering papers absent from that candidate pool. nDCG rewards graded relevance near the top; MRR rewards an early first relevant paper. Values are unweighted averages across all50 queries, including weak queries.','',
        'Supplied relevance grades0/1/2, linear graded gain/log2 discount, positive threshold>=1 for Recall/MRR, unjudged papers retained with zero evaluation credit; two supplied -1 sentinel rows omitted. Established ir_measures providers calculated the scores, independently checked by direct arithmetic for every query. An unjudged paper is not necessarily scientifically irrelevant.','',
        '## Where quality improves or regresses','']
    for name,controls in result['versus'].items():
        for control,c in controls.items():
            lo,hi=c['query_paired_percentile_95']
            lines.append(f"- {NAMES[name]} versus {NAMES[control]}: mean nDCG difference {c['mean_delta']:+.4f}; wins/ties/regressions {c['wins']}/{c['ties']}/{c['regressions']}; exploratory paired-query95% interval [{lo:+.4f}, {hi:+.4f}].")
    lines += ['', 'Intervals use5000 paired bootstrap draws and are unadjusted for repeated experiments. Shared-relevant-paper topics form one connected cluster, so a cluster interval cannot be estimated. These are descriptive uncertainty checks, not independent confirmation or a guarantee about future queries.','',
        '## Resource measurements','',
        '| Model | Preparation s | Mean reranking s | Peak worker RSS MiB | Observed MPS-driver MiB | Requests above1.5 s |',
        '|---|---:|---:|---:|---:|---:|']
    for name in ['ettin32','ettin68']:
        r=methods[name];mem=r['memory']
        lines.append(f"| {NAMES[name]} | {r['preparation_seconds']:.2f} | {r['reranking_only_latency']['mean_seconds']:.3f} | {mem['peak_rss_bytes']/2**20:.1f} | {mem['observed_mps_driver_peak_bytes']/2**20:.1f} | {r['complete_request_latency']['requests_over_1_5']}/50 |")
    for name in ['ettin32_fusion75','ettin68_fusion75']:
        lines.append(f"\n{NAMES[name]} mean fusion-only time: {methods[name]['fusion_only_latency']['mean_seconds']*1000:.3f} ms.")
    lines += ['',
        'Request times include live BM25 retrieval, PostgreSQL fetch, model-worker IPC, tokenization, reranking and final ordering. Each fusion time is actual elapsed time through the same request plus fusion; standalone/fusion share inference rather than representing two independent runs. Preparation (including two synthetic full100 warmups) and browser rendering are excluded from warm request times. One50-query pass per model, serial32M then68M, on the same Mac; workload/thermal drift remains possible. Compare same-session values rather than old sessions under different load.','',
        'Memory is one worker, not the whole app. RSS and MPS counters overlap on unified memory and must not be added. MPS peaks are observed after forwards/load, not continuous high-water marks. Existing2-GiB process/observed-driver guards were preserved.','',
        '## Real query examples','',
        'The cases below are selected after evaluation to illustrate gains and losses versus current32M fusion. They were not used to change search rules. Positions are observed model outputs; we cannot establish the model\'s internal reasoning from these movements.','']
    ordered=sorted(examples,key=lambda e:e['metrics']['ettin68_fusion75']['nDCG@10']-e['metrics']['ettin32_fusion75']['nDCG@10'])
    selected=[ordered[-1],ordered[0]]
    for e in selected:
        lines += [f"### Query {e['query_id']}: {e['query']}",'',
            f"nDCG@10:32M {e['metrics']['ettin32']['nDCG@10']:.4f};32M fusion {e['metrics']['ettin32_fusion75']['nDCG@10']:.4f};68M {e['metrics']['ettin68']['nDCG@10']:.4f};68M fusion {e['metrics']['ettin68_fusion75']['nDCG@10']:.4f}.",'',
            '| Paper ID / title | Supplied relevance | 32M fusion rank | 68M rank | 68M fusion rank |','|---|---|---:|---:|---:|']
        papers=sorted(e['papers'],key=lambda p:min(p['ranks']['ettin32_fusion75'],p['ranks']['ettin68_fusion75']))[:8]
        for p in papers:
            title=p['title'].replace('|','/').replace('\n',' ')
            lines.append(f"| {p['document_id']} — {title} | {p['judgment']} | {p['ranks']['ettin32_fusion75']} | {p['ranks']['ettin68']} | {p['ranks']['ettin68_fusion75']} |")
        if e['query_id']=='8':
            lines += ['', 'The grade2 paper hnbatlj0, “Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters,” moves from rank11 in32M fusion to rank1 in68M fusion. BM25 already ranks it1;68M promotes it from neural rank20 to10, allowing the same fixed lexical contribution to lift it to fused rank1. The unjudged care-home testing item17pav1bg remains neural rank1 but is BM25 rank47, so it drops from fused rank1 to3. This is a concrete example of combining lexical strength with a more favorable neural rank. Query nDCG rises0.5112 to0.8048.']
        if e['query_id']=='33':
            lines += ['', 'For vaccine candidates, the grade2 paper wxagjqbt, “COVID-19 Vaccine Candidates: Prediction and Validation of174 SARS-CoV-2 Epitopes,” falls from32M fusion rank2 to68M fusion rank13 (neural rank3 to24). Another grade2 paper f5xs0tv2 falls from fused rank3 to15. Meanwhile the grade1 item zwf26o63 rises from fused rank20 to3. The new model places some less strongly judged papers ahead of grade2 papers, lowering query nDCG from1.0000 to0.8339. The first result stays relevant, so this loss does not change reciprocal rank.']
        lines.append('')
    lines += ['## Verification and saved artifacts','',
        f"Verified {verified['ranking_rows_checked']:,} saved rows, exact candidate membership, finite scores and deterministic rank order; original32M standalone/fusion IDs, order and scores reproduced exactly. Both model asset manifests reverified. All {verified['protected_files_checked']} protected existing files unchanged.68M maximum raw-score difference from its five-query pilot: {verified['pilot68_max_score_difference']:.9g}; changed pilot ranking observations: {verified['pilot68_changed_top100_observations']}.",'',
        'Each version has its own rankings.tsv, measurements.json and evaluation.json. comparison.json contains aggregate quality, latency and paired uncertainty; examples.json has paper movements; verification.json and source_manifest.json provide reproducibility checks. Partial snapshots retain query-level progress.','',
        'Current Streamlit and defaults remain unchanged. Keep both experimental68M rankings saved regardless of whether the latency/quality tradeoff justifies a later app option.','']
    text = '\n'.join(lines)
    # Human-readable spacing in the report; JSON identifiers remain stable.
    for old,new in [('full50','full 50'),('All50','All 50'),('full100','full 100'),('top100','top 100'),
                    ('the68M','the 68M'),('The68M','The 68M'),('the1.5','the 1.5'),
                    ('current32M','current 32M'),('current32','current 32'),('Both50','Both 50')]:
        text = text.replace(old,new)
    import re
    # Only separate known prose words; never transform document identifiers.
    text = re.sub(r'\b(All|all|Both|both|the|The|current|tested|batch|from|to|versus|at|about|only|regressing|wins|of|rank|grade|over|use|including|full|top|query|topics|score|mean|Existing|Intervals use|Both)(?=\d)',r'\1 ',text)
    text = re.sub(r'(?<=\d)(tokens|papers|queries|topics|seconds|ties|draws|warmups|MiB|GiB)\b',r' \1',text)
    for old,new in [(':32M',': 32M'),(';32M','; 32M'),(';68M','; 68M'),(').68M','). 68M'),
                    (';68M','; 68M'),('32M','32M'),('from1.','from 1.'),('to0.','to 0.')]:
        text = text.replace(old,new)
    (OUT/'REPORT.md').write_text(text)
    (OUT/'completion.json').write_text(json.dumps(dict(status='complete',completed_at_utc=datetime.now(timezone.utc).isoformat(),
        queries=50,variants=4,streamlit_changed=False,old_versions_preserved=True,exploratory=True,
        output_sha256={str(f.relative_to(OUT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in OUT.rglob('*') if f.is_file() and f.name not in ['completion.json','run.log']}),indent=2)+'\n')
    print('Saved REPORT.md and completion manifest')


if __name__=='__main__':
    main()
