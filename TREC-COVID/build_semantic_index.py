"""Checkpointed full-corpus dense index; inference only, no relevance inputs."""

import argparse
import json
import resource
from time import perf_counter

import numpy as np

from semantic_core import ROOT, OUT, MODEL, INDEX, CONFIG, sha, write_json, dense_rank
from semantic_encoder import Encoder


def verify_sources():
    protocol = json.loads((OUT/"protocol.json").read_text())
    for name, expected in protocol["source_sha256"].items():
        if sha(ROOT.parent/name) != expected:
            raise ValueError("Frozen experiment implementation changed")
    return protocol


def load_index():
    spec = json.loads((INDEX/"index_config.json").read_text())
    if spec["config"] != CONFIG or sha(ROOT/"data/raw/corpus.jsonl") != spec["corpus_sha256"]:
        raise ValueError("Index config/corpus differs")
    for name, expected in spec["artifact_sha256"].items():
        if sha(INDEX/name) != expected:
            raise ValueError("Dense index changed")
    ids = json.loads((INDEX/"ids.json").read_text())
    matrix = np.load(INDEX/"embeddings.npy", mmap_mode="r")
    if matrix.shape != (171332,CONFIG["dimension"]) or len(set(ids)) != 171332:
        raise ValueError("Invalid full index")
    return matrix, ids, spec


def main():
    protocol = verify_sources()
    corpus_path = ROOT/"data/raw/corpus.jsonl"
    corpus_hash = sha(corpus_path)
    assert corpus_hash == protocol["corpus_sha256"]
    if (INDEX/"index_config.json").exists():
        raise FileExistsError("Completed index already exists; refusing to overwrite")
    documents = [json.loads(l) for l in corpus_path.read_text().splitlines()]
    ids = [d["_id"] for d in documents]
    texts = [(d.get("title") or "")+"\n"+(d.get("text") or "") for d in documents]
    assert len(documents) == len(set(ids)) == 171332
    checkpoint_signature = dict(config=CONFIG, corpus_sha256=corpus_hash,
                                model_manifest_sha256=sha(MODEL/"manifest.json"),
                                protocol_sha256=sha(OUT/"protocol.json"))
    if INDEX.exists():
        checkpoint = json.loads((INDEX/"progress.json").read_text())
        assert checkpoint["signature"] == checkpoint_signature
        assert json.loads((INDEX/"ids.json").read_text()) == ids
        cursor = checkpoint["next_row"]
        matrix = np.load(INDEX/"embeddings.npy",mmap_mode="r+")
        lengths = np.load(INDEX/"token_lengths.npy",mmap_mode="r+")
    else:
        INDEX.mkdir(parents=True)
        write_json(INDEX/"ids.json", ids)
        matrix = np.lib.format.open_memmap(INDEX/"embeddings.npy",mode="w+",dtype=np.float32,
                                           shape=(len(ids),CONFIG["dimension"]))
        lengths = np.lib.format.open_memmap(INDEX/"token_lengths.npy",mode="w+",dtype=np.int32,shape=(len(ids),))
        cursor = 0
    encoder = Encoder()
    encoder.encode(["Synthetic warmup passage about scientific retrieval."])
    started = perf_counter()
    start_row = cursor
    while cursor < len(ids):
        end = min(cursor+256,len(ids))
        vectors, token_lengths = encoder.encode(texts[cursor:end])
        for j,text in enumerate(texts[cursor:end]):
            if not text.strip():
                vectors[j] = 0
        matrix[cursor:end] = vectors
        lengths[cursor:end] = token_lengths
        matrix.flush(); lengths.flush()
        cursor = end
        temp = INDEX/"progress.next.json"
        write_json(temp,dict(signature=checkpoint_signature,next_row=cursor))
        temp.replace(INDEX/"progress.json")
        if cursor%4096==0 or cursor==len(ids):
            elapsed = perf_counter()-started
            print(f"ENCODED {cursor}/{len(ids)}, {(cursor-start_row)/max(elapsed,.001):.0f} docs/s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.0f} MiB",flush=True)
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 3.5*2**30:
            raise MemoryError("3.5 GiB sampled peak guard; progress preserved")
    norms = np.linalg.norm(matrix,axis=1)
    empty = [i for i,t in enumerate(texts) if not t.strip()]
    assert np.all(np.isfinite(matrix)) and np.allclose(norms[[i for i in range(len(ids)) if i not in empty]],1,atol=1e-5)
    assert all(norms[i]==0 for i in empty)
    # Re-encode a nonconsecutive sample after all rows were written.
    sample = np.linspace(0,len(ids)-1,64,dtype=int)
    replay,_ = encoder.encode([texts[i] for i in sample])
    for j,i in enumerate(sample):
        if not texts[i].strip(): replay[j]=0
    np.testing.assert_allclose(replay,matrix[sample],atol=1e-6,rtol=1e-5)
    spec = dict(config=CONFIG,model_manifest_sha256=sha(MODEL/"manifest.json"),corpus_sha256=corpus_hash,
                rows=len(ids),dimensions=CONFIG["dimension"],dtype="float32",empty_ids=[ids[i] for i in empty],
                build_seconds=perf_counter()-started,device=encoder.device,
                peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                token_lengths=dict(max=int(lengths.max()),mean=float(lengths.mean())),
                truncated_documents=0,all_nonempty_unit_norm=True,reencoded_sample=64,
                artifact_sha256={n:sha(INDEX/n) for n in ["embeddings.npy","ids.json","token_lengths.npy"]})
    write_json(INDEX/"index_config.json",spec)
    print(json.dumps(spec,indent=2),flush=True)


def query_command(query, output):
    verify_sources()
    matrix,ids,_ = load_index()
    encoder = Encoder()
    tick = perf_counter()
    if query.strip():
        vector,_ = encoder.encode([query.strip()],query=True)
        rows = dense_rank(matrix,vector[0],ids,CONFIG["candidate_depth"])
    else:
        rows=[]
    write_json(output,dict(query=query.strip(),rankings=rows,latency_ms=(perf_counter()-tick)*1000))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query')
    parser.add_argument('--output')
    args=parser.parse_args()
    query_command(args.query,args.output) if args.query is not None else main()
