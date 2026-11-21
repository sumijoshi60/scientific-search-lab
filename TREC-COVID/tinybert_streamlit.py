"""Run the frozen cross-encoder in its isolated environment, after retrieval."""

import json
import math
from pathlib import Path
import subprocess
import tempfile

from semantic_core import ROOT, sha


OUT=ROOT/'results/tinybert_rerank'


def tinybert_signature():
    protocol=json.loads((OUT/'protocol.json').read_text())
    path=OUT/'model_spec.json'
    if sha(path)!=protocol['model_spec_sha256']:
        raise ValueError('Evaluated TinyBERT specification changed')
    spec=json.loads(path.read_text())
    for name,expected in spec['source_sha256'].items():
        if sha(ROOT.parent/name)!=expected:
            raise ValueError('Evaluated TinyBERT implementation changed')
    files=[ROOT/spec['model_path']/name for name in spec['model_files_sha256']]
    return (sha(path),tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in files))


def rerank_candidates(query,candidates):
    if not candidates:
        return dict(query=query,results=[],trace=dict(candidates=0,truncated_ids=[],latency_ms=0.))
    if len(candidates)>100:
        raise ValueError('TinyBERT comparison supports up to100 hybrid candidates')
    with tempfile.TemporaryDirectory(prefix='streamlit-tinybert-') as directory:
        source=Path(directory)/'candidates.json';output=Path(directory)/'reranked.json'
        source.write_text(json.dumps(dict(query=query,candidates=candidates)))
        try:
            subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(ROOT/'tinybert_reranker.py'),
                '--input',str(source),'--output',str(output)],check=True,capture_output=True,text=True,timeout=180)
        except subprocess.CalledProcessError as error:
            raise ValueError('TinyBERT could not run: '+error.stderr[-1200:]) from error
        except subprocess.TimeoutExpired as error:
            raise ValueError('TinyBERT timed out while loading or scoring.') from error
        result=json.loads(output.read_text())
    before={d['document_id']:d for d in candidates}
    rows=result['results']
    if (result['query']!=query or len(rows)!=len(candidates)
            or {d['document_id'] for d in rows}!=set(before)
            or result['trace']['candidates']!=len(candidates)
            or any(not math.isfinite(d['score']) for d in rows)):
        raise ValueError('Reranking changed the hybrid candidate set')
    for d in rows:
        original=before[d['document_id']]
        if d['hybrid_rank']!=original['rank'] or not math.isclose(d['hybrid_score'],original['score'],abs_tol=1e-12):
            raise ValueError('Reranker movement does not match the hybrid input')
    return result
