"""One real cache fill, then repeated and restarted reads with pipeline forbidden."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from streamlit_result_cache import CachedSearch,ROOT
from streamlit_haiku_engine import HaikuStreamlitSearch,METHOD
from haiku_live_client import HaikuUnavailable

OUT=ROOT/'results/complete_result_cache_v1'


def save(name,obj):
    path=OUT/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def main():
    with (OUT/'live_attempts.json').open('x') as f:json.dump([],f)
    attempts=[];engine=CachedSearch();native=engine.haiku_client._request
    query='what is the origin of COVID-19'
    def request(key,session,path,body):
        if path!='/v1/messages':return native(key,session,path,body)
        if len(attempts)>=2:raise HaikuUnavailable('Cache verification two-call cap reached')
        item=dict(status='reserved',reserved_usd='0.005512');attempts.append(item);save('live_attempts.json',attempts)
        response=native(key,session,path,body);item.update(status='completed',usage=response.get('usage'))
        save('live_attempts.json',attempts);return response
    engine.haiku_client._request=request
    try:
        preparation=engine.prepare(METHOD);assert engine.haiku_client.reserved==0
        fresh=engine.search(METHOD,query,10,compare_versions=False)
        save('first_search.json',fresh)
        assert fresh['result_cache']['stored'] and not fresh['haiku_trace']['fallback']
        hits=[]
        with patch.object(HaikuStreamlitSearch,'search',side_effect=AssertionError('Pipeline executed on cache hit')),\
             patch.object(HaikuStreamlitSearch,'prepare',side_effect=AssertionError('Preparation executed on cache hit')),\
             patch.object(engine.haiku_client,'_request',side_effect=AssertionError('API executed on cache hit')):
            for _ in range(3):
                result=engine.search(METHOD,query,10,compare_versions=False)
                assert result['result_cache']['hit'] and result['results']==fresh['results']
                assert result['result_cache']['current_api_calls']==0
                hits.append(result['request_latency_seconds'])
        engine.close();second=CachedSearch()
        try:
            with patch.object(HaikuStreamlitSearch,'search',side_effect=AssertionError('Pipeline executed after restart')),\
                 patch.object(HaikuStreamlitSearch,'prepare',side_effect=AssertionError('Preparation executed after restart')):
                restarted=second.search(METHOD,query,10,compare_versions=False)
                assert restarted['result_cache']['hit'] and restarted['results']==fresh['results']
                assert second.minilm_engine is None and second.haiku_client.reserved==0
        finally:second.close()
        manifest=json.loads((OUT/'protected_before.json').read_text())
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest.items())
        report=dict(status='passed',first_request_seconds=fresh['request_latency_seconds'],
            first_pipeline_seconds=fresh['result_cache'].get('original_request_seconds',fresh['request_latency_seconds']),
            same_engine_cached_seconds=hits,reopened_engine_cached_seconds=restarted['request_latency_seconds'],
            rankings_titles_abstracts_scores_identical=True,pipeline_forbidden_on_hits=True,
            no_LLM_calls_on_hits=True,persists_across_engine_restart=True,
            real_PostgreSQL_MiniLM_and_Haiku_on_fill=True,prepare=preparation,paid_calls=len(attempts),
            cost_usd=fresh['haiku_trace']['known_cost_usd'],retries=fresh['haiku_trace']['retried'],
            existing_settings_models_and_evaluations_preserved=True)
        save('verification.json',report);print(json.dumps(report,indent=2),flush=True)
    finally:engine.close()


if __name__=='__main__':main()
