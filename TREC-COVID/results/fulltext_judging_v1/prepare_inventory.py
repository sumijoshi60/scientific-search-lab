"""Freeze a null-only full-text evidence extension; preserve prior benchmarks."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent
OLD = ROOT / 'results/ai_judging_full_v1'
EVAL = ROOT / 'results/new_questions_stage_eval_v1'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(p, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(p)


def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s).casefold() if c.isalnum())


def identifiers(d):
    url = d.get('metadata', {}).get('url', '')
    pmid = str(d.get('metadata', {}).get('pubmed_id', '')).strip()
    return dict(pmcids=sorted(set(re.findall(r'PMC\d+', url))),
                pmids=sorted(set(([pmid] if pmid.isdigit() else []) + re.findall(r'/pubmed/(\d+)', url))),
                dois=sorted(set(x.rstrip('.,)').casefold() for x in re.findall(r'10\.\d{4,9}/[^\s;]+', url))))


def main():
    if (HERE / 'inventory.json').exists():
        raise FileExistsError('Inventory already frozen; preserve it.')
    HERE.mkdir(exist_ok=True)
    for name in ['sources', 'metadata', 'judge_packets', 'judgments']:
        (HERE / name).mkdir(exist_ok=True)
    rows = json.loads((OLD / 'ai_relevance_judgments.json').read_text())
    eligible = [r for r in rows if r['grade'] is None]
    target_ids = {r['paper_id'] for r in eligible}
    docs = {}
    raw = ROOT / 'data/raw/corpus.jsonl'
    with raw.open() as f:
        for line in f:
            d = json.loads(line)
            if d['_id'] in target_ids:
                docs[d['_id']] = d
    assert set(docs) == target_ids
    targets = {norm(d['title']) for d in docs.values()}
    related = defaultdict(list)
    with raw.open() as f:
        for line in f:
            d = json.loads(line)
            if norm(d['title']) in targets and any(identifiers(d).values()):
                related[norm(d['title'])].append(d)
    before = {}
    for folder in [OLD, EVAL, ROOT / 'results/ai_judging_pilot_v1',
                   ROOT / 'results/blind_question_drafts_v1', ROOT / 'results/blind_judging_guides_v1']:
        for p in folder.rglob('*'):
            if p.is_file():
                before[str(p.relative_to(BASE))] = sha(p)
    for name in ['TREC-COVID', 'SciFact', 'Country Search']:
        for p in (BASE / name).glob('*.py'):
            before[str(p.relative_to(BASE))] = sha(p)
    write(HERE / 'protected_before.json', before)
    pairs = defaultdict(list)
    for row in eligible:
        pairs[row['paper_id']].append(dict(query_id=row['query_id'], baseline_packet_id=row['packet_id']))
    inventory = []
    for paper_id in sorted(target_ids):
        d = docs[paper_id]
        own = identifiers(d)
        candidates = [dict(paper_id=x['_id'], title=x['title'], identifiers=identifiers(x), metadata=x['metadata'])
                      for x in related[norm(d['title'])]]
        inventory.append(dict(paper_id=paper_id, title=d['title'], original_abstract=d['text'],
                              original_metadata=d['metadata'], identifiers=own,
                              normalized_title=norm(d['title']), local_title_candidates=candidates,
                              eligible_pairs=pairs[paper_id], pair_count=len(pairs[paper_id])))
    # Availability and reuse order only; graders never receive this inventory.
    inventory.sort(key=lambda r: (-r['pair_count'], -bool(r['identifiers']['pmcids']), r['paper_id']))
    write(HERE / 'inventory.json', inventory)
    write(HERE / 'protocol.json', dict(
        status='prospective_null_only_fulltext_extension', created_utc=datetime.now(timezone.utc).isoformat(),
        eligible_pairs=len(eligible), corpus_paper_ids=len(target_ids),
        baseline_labels=str(OLD.relative_to(BASE) / 'ai_relevance_judgments.json'),
        baseline_labels_sha256=sha(OLD / 'ai_relevance_judgments.json'),
        baseline_rankings_sha256=sha(EVAL / 'rankings.tsv'),
        evidence_policy_amendment='The existing title/abstract-only restriction is extended to verified primary full text for baseline-null records only. A missing abstract no longer mandates null when verified full text is adequate. All question texts, per-question relevance guides, known grades and search settings stay frozen.',
        sources='Official primary publisher/PMC/EuropePMC full-text services. No paid APIs, broad corpus download, search snippets or abstract-only substitutes.',
        identity_policy='Prefer original exact PMCID/PMID/DOI plus concordant title. Missing-ID corpus aliases require a specific normalized title and consistent identifiers; generic/ambiguous matches remain unresolved. Record source metadata/date/version. Never substitute a different preprint, later publication or known revised findings silently.',
        version_limit='Current retrieved copies can be checked against indexed identifiers/title/publication history, but are not claimed to be byte-identical to the2020 corpus snapshot. Suspected mismatched/later versions remain ungraded.',
        completeness_policy='Require substantive original body text, retaining sections and tables. References/citing studies/snippets do not establish this paper\'s findings. If required tables/figures/supplements are missing or relevance remains unresolved, retain null.',
        judging_policy='Source/rank/score masked AI judging with unchanged0/1/2 guides. Exact short evidence excerpt and section/paragraph/table locator required for new grades. No inferred facts. Unavailable/ambiguous/unclear remain null. No human validation claimed.',
        source_reuse='Retrieve/cache once per verified source; distinct corpus paper IDs and query-paper pairs remain separate. Equivalent source aliases can share source evidence, never merged qrels identities.',
        scope='Attempt every eligible paper, record failures. Save a new judgment version and recompute bounds from saved rankings only; no new searches, LLM reranking or API spending.',
        source_routes=['https://www.ebi.ac.uk/europepmc/webservices/rest/',
                       'https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/'],
        old_artifacts_preserved=True, paid_API_calls=0))
    print(json.dumps(dict(eligible_pairs=len(eligible), corpus_paper_ids=len(target_ids),
                          normalized_titles=len(targets), protected_files=len(before))), flush=True)


if __name__ == '__main__':
    main()
