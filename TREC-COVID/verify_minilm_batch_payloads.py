"""Capture Haiku request bytes offline; no credentials, transport or generation."""
import hashlib
import json
from unittest.mock import patch

from benchmark_minilm_batches import OUT,fixtures,write
from haiku_live_client import HaikuLiveClient,HaikuUnavailable


def main():
    data=fixtures();captures={}
    for batch in [16,8,32]:
        report=json.loads((OUT/f'batch{batch}.json').read_text())
        if report['status']!='complete':raise ValueError('Incomplete batch run')
        client=HaikuLiveClient();bodies={}
        try:
            for row in report['rows']:
                q=row['query_id'];lookup={p['document_id']:p for p in data[q]['papers']}
                papers=[dict(lookup[d],rank=i,score=row['scores'][d]) for i,d in enumerate(row['ranking_ids'],1)]
                def capture(key,session,path,body):
                    if path.endswith('count_tokens'):return dict(input_tokens=10000)
                    bodies[q]=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest()
                    raise HaikuUnavailable('Offline capture: no transport called')
                with patch.object(client,'_preflight',return_value=('offline-placeholder',None)),\
                     patch.object(client,'_request',side_effect=capture):
                    client.rerank(data[q]['query'],papers)
                if q not in bodies:raise ValueError('Request not captured')
        finally:client.close()
        captures[batch]=bodies
    matches={str(b):sum(captures[b][q]==captures[16][q] for q in data) for b in [8,16,32]}
    result=dict(queries=50,paid_calls=0,transport_calls=0,credential_reads=0,
        generation_request_hashes={str(b):v for b,v in captures.items()},identical_request_counts_vs16=matches,
        note='Real client request construction, intercepted before HTTP. Changed numeric scores are not sent to Haiku.')
    write(OUT/'haiku_payload_equivalence.json',result)
    print(json.dumps(dict(identical_request_counts_vs16=matches,paid_calls=0)))


if __name__=='__main__':main()
