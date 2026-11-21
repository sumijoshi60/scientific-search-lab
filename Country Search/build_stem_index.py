"""Build a separate log-TF index with Snowball English stemming.

Run: .venv/bin/python build_stem_index.py
Existing development counts are merged by stem, then IDF is refitted on the
same passages. No question labels or held-out texts contribute to fitting.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from create_database import PROJECT_DIR
from build_idf import calculate_idf
from build_tfidf import vectorize
from normalization import STEMMER_VERSION, english_stemmer, stem_token


def merge_counts(counts):
    merged = Counter()
    for token, count in counts.items():
        merged[stem_token(token)] += count
    return dict(sorted(merged.items()))


def main():
    english_stemmer()
    base = PROJECT_DIR / 'data'
    target = base / 'stemmed'
    source = json.loads((base / 'term_frequencies.json').read_text())
    if source['split'] != 'development' or len(source['passages']) != source['passage_count']:
        raise ValueError('Expected valid development-only term counts.')
    if len({p['passage_id'] for p in source['passages']}) != source['passage_count']:
        raise ValueError('Duplicate passage IDs.')
    records = []
    for p in source['passages']:
        counts = merge_counts(p['term_counts'])
        records.append({**p, 'term_counts': counts, 'unique_token_count': len(counts)})
    vocabulary, terms = calculate_idf([p['term_counts'] for p in records])
    now = datetime.now(timezone.utc).isoformat()
    meta = {'created_at': now, 'split': 'development', 'article_count': source['article_count'],
            'passage_count': len(records), 'normalization': 'snowball', 'stemmer': 'English',
            'stemmer_package': 'snowballstemmer', 'stemmer_version': STEMMER_VERSION}
    target.mkdir(exist_ok=True)
    def save(name, value):
        (target / name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    save('term_frequencies.json', {**source, **meta, 'passages': records,
         'source_sha256': hashlib.sha256((base/'term_frequencies.json').read_bytes()).hexdigest()})
    save('vocabulary.json', vocabulary)
    save('idf.json', {**meta, 'formula': 'ln(N / document_frequency)', 'vocabulary_size': len(vocabulary),
         'source_sha256': hashlib.sha256((target/'term_frequencies.json').read_bytes()).hexdigest(), 'terms': terms})
    idf = {t:s['idf'] for t,s in terms.items()}
    vectors = []
    for p in records:
        _, magnitude, weights = vectorize(p['term_counts'], idf, 'log')
        vectors.append({k:p[k] for k in ['passage_id','article_id','country','position']} |
                       {'magnitude_before_normalization': magnitude, 'weights': weights})
    sources = ['term_frequencies.json','idf.json','vocabulary.json','../term_frequencies.json',
               '../../preprocess.py','../../normalization.py','../../build_stem_index.py','../../build_idf.py','../../build_tfidf.py']
    hashes = {name:hashlib.sha256((target/name).read_bytes()).hexdigest() for name in sources}
    save('tfidf_vectors_log.json', {**meta, 'tf_mode':'log', 'normalization': 'L2',
         'token_normalization':'snowball', 'tfidf_formula':'(1 + ln(count)) * ln(N / df)',
         'source_sha256':hashes,'dimensions':len(vocabulary),
         'empty_vector_count':sum(not v['weights'] for v in vectors),'passages':vectors})
    print(f'Saved separate stemmed index: {len(records)} passages; {len(vocabulary)} terms, formerly {len(json.loads((base/"vocabulary.json").read_text()))}.')


if __name__ == '__main__':
    main()
