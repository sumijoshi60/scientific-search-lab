"""Real PostgreSQL/MPS Streamlit engine with intercepted, recorded Haiku replies."""
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

from streamlit_haiku_engine import HaikuStreamlitSearch,METHOD,MINILM_BATCH_SIZE
from quality_cross_encoder import MiniLM
from quality_experiment_search import QualitySearch,ROOT

OUT=ROOT/'results/minilm_batch8_streamlit_v1'
REF=ROOT/'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1'


def main():
    if (OUT/'verification.json').exists():raise FileExistsError('Verification already saved')
    assert MINILM_BATCH_SIZE==8
    assert inspect.signature(MiniLM).parameters['batch_size'].default==16
    assert inspect.signature(QualitySearch).parameters['minilm_batch_size'].default==16
    engine=HaikuStreamlitSearch();rows=[];active={}
    try:
        def capture_search(query,method,top_k):
            result=native_search(query,method,top_k);active['base']=result;return result

        def response(key,session,path,body):
            if path.endswith('count_tokens'):return dict(input_tokens=10000)
            papers=active['base']['results'];q=active['query_id']
            ids=json.loads(body['messages'][0]['content'])['papers']
            mapping={p['document_id']:label['id'] for p,label in zip(papers[:20],ids)}
            expected=json.loads((REF/'queries'/f'{q}.json').read_text())['ranking_ids']
            recorded=json.loads((REF/'responses'/f'{q}_1.json').read_text())
            recorded['content']=[dict(type='text',text=json.dumps(dict(ranking=[mapping[d] for d in expected[:20]])))]
            return recorded

        with patch.object(engine.haiku_client,'_preflight',return_value=('offline-placeholder',None)),\
             patch.object(engine.haiku_client,'_request',side_effect=response):
            preparation=engine.prepare(METHOD)
            assert engine.haiku_client.reserved==0
            stats=engine.minilm_engine.minilm.stats()
            assert stats['loaded'] and stats['batch_size']==8 and stats['device']=='mps'
            native_search=engine.minilm_engine.search
            with patch.object(engine.minilm_engine,'search',side_effect=capture_search):
                for q in ['1','12','50']:
                    active.clear();active['query_id']=q
                    fixture=json.loads((REF/'fixtures'/f'{q}.json').read_text())
                    expected=json.loads((REF/'queries'/f'{q}.json').read_text())['ranking_ids']
                    result=engine.search(METHOD,fixture['query'],20,compare_versions=q=='12')
                    base=active['base'];saved=fixture['papers']
                    assert base['ranking_ids']==[p['document_id'] for p in saved]
                    delta=max(abs(a['score']-b['score']) for a,b in zip(base['results'],saved))
                    assert delta<=0.000002
                    assert [p['document_id'] for p in result['results']]==expected[:20]
                    assert not result['haiku_trace']['fallback']
                    assert result['haiku_trace']['prompt_version']=='clearer_relevance_v1'
                    assert all(p['score'] is None for p in result['results'])
                    if q=='12':assert set(result['comparisons'])=={'minilm',METHOD}
                    rows.append(dict(query_id=q,local_seconds=result['baseline_request_seconds'],
                        local_order_matches_saved=True,max_score_difference=delta,Haiku_replay_order_matches=True))
        manifest=json.loads((OUT/'protected_before.json').read_text())
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest.items())
        report=dict(status='passed',actual_worker=stats,preparation=preparation,queries=rows,
            real_PostgreSQL_and_MPS=True,recorded_Haiku_responses_only=True,network_calls=0,paid_calls=0,
            standalone_batch16_defaults_preserved=True,protected_sources_and_evaluations_unchanged=True)
        (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
    finally:engine.close()


if __name__=='__main__':main()
