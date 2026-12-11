"""Create an additional index; never overwrite the original BM25 model."""
import json
import resource
import sys
from time import perf_counter
from pathlib import Path
import joblib

from inverted_bm25 import INDEX,ROOT,sha,write_postings

if __name__=='__main__':
    if INDEX.exists():raise SystemExit('Index folder already exists; refusing to replace it')
    started=perf_counter();source=ROOT/'results/exploratory/bm25/model.joblib'
    spec=json.loads((source.parent/'summary.json').read_text())
    if sha(source)!=spec['model_sha256']:raise ValueError('Original model checksum mismatch')
    model=joblib.load(source,mmap_mode='r')
    if len(model.ids)!=171332 or model.ids!=[d['_id'] for d in model.documents]:raise ValueError('Invalid source model')
    print('Loaded original BM25; deriving postings',flush=True)
    manifest=write_postings(model,INDEX)
    manifest.update(original_model_sha256=spec['model_sha256'],corpus_sha256=sha(ROOT/'data/raw/corpus.jsonl'),
        source_sha256=sha(Path(__file__).with_name('inverted_bm25.py')),
        build_seconds=perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    (INDEX/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)
