"""One bounded live search through the actual UI engine; no benchmark overwrite."""
import hashlib
import json
from pathlib import Path

from streamlit_haiku_engine import HaikuStreamlitSearch,METHOD

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/haiku_streamlit_v1'


def main():
    if (OUT/'live_verification.json').exists():raise FileExistsError('Live verification already recorded; no paid repeat')
    pilot=ROOT/'resource_pilots/minilm_haiku_pilot_v1'
    fixture=json.loads((pilot/'candidates.json').read_text())['1']
    baseline=json.loads((pilot/'measurements.json').read_text())['queries']['1']
    engine=HaikuStreamlitSearch()
    try:
        preparation=engine.prepare(METHOD)
        if engine.haiku_client.reserved!=0:raise ValueError('Preparation spent Claude budget')
        result=engine.search(METHOD,fixture['query'],20,compare_versions=True)
        control=result['comparisons']['minilm']['results']
        if [p['document_id'] for p in control]!=baseline['minilm_ids'][:20]:raise ValueError('MiniLM control IDs/order differ')
        if max(abs(p['score']-s) for p,s in zip(control,baseline['minilm_scores']))>1e-5:raise ValueError('MiniLM control scores differ')
        trace=result['haiku_trace']
        if trace['api_calls']>2:raise ValueError('Too many paid attempts')
        if not trace['fallback'] and any(p['score'] is not None for p in result['results']):raise ValueError('LLM confidence fabricated')
        proof=dict(status='passed' if not trace['fallback'] else 'fallback_observed',query_id_for_verification_only='1',
            preparation=preparation,haiku_trace=trace,request_seconds=result['request_latency_seconds'],
            baseline_seconds=result['baseline_request_seconds'],ids=[p['document_id'] for p in result['results']],
            live_postgres_minilm_control_matches_saved=True,one_shared_base_and_llm_pass=True,
            paid_calls_during_prepare=0,streamlit_option=METHOD)
        (OUT/'live_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
        manifest=json.loads((OUT/'protected_before.json').read_text())
        changed=[p for p,h in manifest.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
        if changed:raise ValueError('Protected files changed: '+repr(changed))
        (OUT/'preservation.json').write_text(json.dumps(dict(existing_sources_models_rankings_evaluations_unchanged=True,
            authorized_UI_changes=['app.py','README.md'],previous_UI_saved=True),indent=2)+'\n')
        print(json.dumps(proof,indent=2))
    finally:engine.close()


if __name__=='__main__':main()
