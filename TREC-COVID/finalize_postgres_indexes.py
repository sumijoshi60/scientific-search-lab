"""Publish one complete local build bundle, then audit against preserved assets."""
import json
from postgres_dataset import ROOT,BUILT,REPORT
from semantic_core import sha


def main():
    target=BUILT/'bundle.json'
    if target.exists():raise FileExistsError('Bundle already exists; refusing replacement')
    specs={n:json.loads((BUILT/n/'manifest.json').read_text()) for n in ['bm25','semantic']}
    if specs['bm25']['dataset']!=specs['semantic']['dataset']:raise ValueError('Builds used different database snapshots')
    spec=dict(dataset=specs['bm25']['dataset'],manifests={n:sha(BUILT/n/'manifest.json') for n in specs},
        provenance='Both indexes rebuilt from PostgreSQL, using the original recipes; original indexes retained')
    audit={}
    folders={'bm25':ROOT/'data/index/bm25_inverted','semantic':ROOT/'data/index/semantic_static_retrieval'}
    for name,manifest in specs.items():
        audit[name]={n:dict(new_sha256=h,original_sha256=sha(folders[name]/n),byte_identical=h==sha(folders[name]/n))
                     for n,h in manifest['artifact_sha256'].items()}
    # Differences are reported and require quality verification, never hidden by replacing old assets.
    (REPORT/'artifact_comparison.json').write_text(json.dumps(audit,indent=2)+'\n')
    temp=BUILT/'bundle.next.json';temp.write_text(json.dumps(spec,indent=2)+'\n');temp.replace(target)
    print('Complete database-built bundle:',target)
    print('Byte-identical artifacts:',sum(r['byte_identical'] for a in audit.values() for r in a.values()),'/',sum(map(len,audit.values())))


if __name__=='__main__':main()
