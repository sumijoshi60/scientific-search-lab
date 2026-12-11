"""Database-index asset validation shared by lexical and neural environments."""
import json
import numpy as np
from postgres_dataset import BUILT,ROOT,identity
from persistent_neural_client import file_signature
from semantic_core import sha,CONFIG,MODEL


def bundle():
    spec=json.loads((BUILT/'bundle.json').read_text())
    for name,h in spec['manifests'].items():
        if sha(BUILT/name/'manifest.json')!=h:raise ValueError('Database-built index manifest changed')
    return spec


def signature(method=None):
    names=[method] if method else ['bm25','semantic'];paths=[BUILT/'bundle.json']
    for name in names:
        folder=BUILT/name;spec=json.loads((folder/'manifest.json').read_text())
        paths.extend([folder/'manifest.json',*[folder/n for n in spec['artifact_sha256']]])
    return file_signature(paths)


def verify(method,expected=None):
    b=bundle();folder=BUILT/method;spec=json.loads((folder/'manifest.json').read_text())
    if spec['dataset']!=b['dataset'] or (expected is not None and spec['dataset']!=identity(expected)):
        raise ValueError('Database and built indexes represent different dataset versions')
    for name,h in spec['recipe_source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Database index scoring recipe changed: '+name)
    for name,h in spec['artifact_sha256'].items():
        if sha(folder/name)!=h:raise ValueError('Database index artifact checksum mismatch: '+name)
    return spec


def load_dense(expected):
    spec=verify('semantic',expected)
    if spec['config']!=CONFIG or spec['model_manifest_sha256']!=sha(MODEL/'manifest.json'):
        raise ValueError('Semantic model/configuration differs from the database build')
    ids=json.loads((BUILT/'semantic/ids.json').read_text())
    matrix=np.load(BUILT/'semantic/embeddings.npy',mmap_mode='r')
    if matrix.shape!=(spec['dataset']['documents'],CONFIG['dimension']) or len(set(ids))!=len(ids):
        raise ValueError('Invalid database dense index')
    return matrix,ids
