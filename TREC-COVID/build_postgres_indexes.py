"""Rebuild current BM25/dense indexes from PostgreSQL; retain all original assets."""
import argparse
import json
import resource
import shutil
from time import perf_counter

import numpy as np
from postgres_corpus_client import CorpusClient
from postgres_dataset import ROOT,BUILT,REPORT,identity
from semantic_core import sha,CONFIG,MODEL


def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('method',choices=['bm25','semantic'])
    args=parser.parse_args();folder=BUILT/args.method
    if folder.exists():raise FileExistsError('Build folder exists; refusing to replace '+str(folder))
    if shutil.disk_usage(ROOT).free<3*2**30:raise ValueError('Less than 3 GiB free before build')
    BUILT.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    client=CorpusClient(timeout=60);tick=perf_counter()
    try:
        with client.snapshot() as version:
            dataset=identity(version)
            if args.method=='bm25':
                from exploratory_models import BM25Ranker
                from inverted_bm25 import write_postings
                documents=[]
                for batch in client.batches(version):
                    documents.extend(dict(_id=d['_id'],title=d['title'],text=d['text']) for d in batch)
                print('Read',len(documents),'papers from one PostgreSQL snapshot; fitting original BM25 recipe',flush=True)
                model=BM25Ranker(documents)
                manifest=write_postings(model,folder)
                manifest.update(dataset=dataset,source='PostgreSQL repeatable-read snapshot',
                    recipe_source_sha256={n:sha(ROOT/n) for n in ['exploratory_models.py','inverted_bm25.py','tfidf_pipeline.py']})
                save(folder/'manifest.json',manifest)
            else:
                from semantic_encoder import Encoder
                folder.mkdir()
                matrix=np.lib.format.open_memmap(folder/'embeddings.npy',mode='w+',dtype=np.float32,shape=(version['documents'],CONFIG['dimension']))
                lengths=np.lib.format.open_memmap(folder/'token_lengths.npy',mode='w+',dtype=np.int32,shape=(version['documents'],))
                encoder=Encoder();encoder.encode(['Synthetic warmup passage about scientific retrieval.'])
                ids=[];empty=[];cursor=0
                for batch in client.batches(version):
                    texts=[d['title']+'\n'+d['text'] for d in batch]
                    vectors,tokens=encoder.encode(texts)
                    for j,text in enumerate(texts):
                        if not text.strip():vectors[j]=0;empty.append(batch[j]['_id'])
                    end=cursor+len(batch);matrix[cursor:end]=vectors;lengths[cursor:end]=tokens
                    ids.extend(d['_id'] for d in batch);cursor=end
                    if cursor%8192==0 or cursor==version['documents']:
                        matrix.flush();lengths.flush();print('Encoded from PostgreSQL',cursor,'/',version['documents'],flush=True)
                    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>3.5*2**30:raise MemoryError('Dense build exceeded 3.5 GiB peak guard')
                matrix.flush();lengths.flush()
                if cursor!=version['documents'] or not np.all(np.isfinite(matrix)):raise ValueError('Invalid dense build')
                norms=np.linalg.norm(matrix,axis=1);nonempty=np.array([d not in set(empty) for d in ids])
                if not np.allclose(norms[nonempty],1,atol=1e-5) or np.any(norms[~nonempty]!=0):raise ValueError('Invalid dense row norms')
                save(folder/'ids.json',ids)
                manifest=dict(dataset=dataset,source='PostgreSQL repeatable-read snapshot',config=CONFIG,empty_ids=empty,
                    model_manifest_sha256=sha(MODEL/'manifest.json'),
                    recipe_source_sha256={n:sha(ROOT/n) for n in ['semantic_encoder.py','semantic_core.py']},
                    artifact_sha256={n:sha(folder/n) for n in ['embeddings.npy','token_lengths.npy','ids.json']})
                save(folder/'manifest.json',manifest)
        report=dict(method=args.method,dataset=dataset,documents=version['documents'],original_corpus_file_read=False,
            original_index_or_model_used_as_build_input=False,seconds=perf_counter()-tick,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),manifest_sha256=sha(folder/'manifest.json'))
        save(REPORT/(args.method+'_build.json'),report);print(json.dumps(report),flush=True)
    finally:client.close()


if __name__=='__main__':main()
