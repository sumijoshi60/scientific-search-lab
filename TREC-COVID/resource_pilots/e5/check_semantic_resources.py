"""Pilot neural inference on deterministic corpus records, without queries/qrels."""

import json
import resource
import time

import numpy as np

from semantic_core import ROOT, CONFIG, write_json
from semantic_encoder import Encoder


def main():
    documents = [json.loads(l) for l in (ROOT/"data/raw/corpus.jsonl").read_text().splitlines()]
    selected = np.linspace(0, len(documents)-1, 128, dtype=int).tolist()
    texts = [(documents[i].get("title") or "")+"\n"+(documents[i].get("text") or "") for i in selected]
    encoder = Encoder()
    encoder.encode(["Synthetic warmup passage about scientific retrieval."])
    trials = []
    order = np.argsort(encoder.tokenizer([CONFIG["document_prefix"]+t for t in texts], truncation=False,
                                       return_length=True, verbose=False)["length"], kind="stable")
    texts = [texts[i] for i in order]
    for batch in [32,64]:
        start = time.perf_counter()
        vectors, lengths = [], []
        for i in range(0,len(texts),batch):
            v,l = encoder.encode(texts[i:i+batch]); vectors.extend(v); lengths.extend(l)
        elapsed = time.perf_counter()-start
        norms = np.linalg.norm(vectors,axis=1)
        assert np.allclose(norms,1,atol=1e-5)
        record = dict(batch_size=batch,seconds=elapsed,documents_per_second=len(texts)/elapsed,
                      estimated_full_corpus_minutes=elapsed*len(documents)/len(texts)/60,
                      peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                      truncated_sample=sum(n>CONFIG["max_length"] for n in lengths))
        if encoder.device=="mps":
            record["gpu_driver_MiB"]=encoder.torch.mps.driver_allocated_memory()/2**20
        trials.append(record)
        print(json.dumps(record),flush=True)
    write_json(ROOT/"semantic_resource_check_optimized.json",dict(device=encoder.device,sample_ids=[documents[i]["_id"] for i in selected],
        trials=trials,chosen_batch_size=64,config=CONFIG,quality_metrics_or_qrels_used=False))


if __name__=="__main__":
    main()
