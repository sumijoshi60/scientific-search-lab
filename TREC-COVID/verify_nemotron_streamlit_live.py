"""One submitted real free API search through Streamlit; no benchmark rerun."""
import gc
import json
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parent


def main():
    out=ROOT/'results/nemotron_streamlit/live_verification.json'
    if out.exists():raise FileExistsError('Live check already saved; avoid duplicate API calls')
    record=json.loads((ROOT/'results/ndcg_improvement/nemotron_single_full_v1/queries/9.json').read_text())
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=180).run()
    try:
        assert not app.exception and app.selectbox(key='trec_model').value=='Original TF-IDF'
        app.selectbox(key='trec_model').select('Ettin-68M + BM25 + Nemotron (free)').run()
        assert not app.exception and not app.error
        app.checkbox(key='compare_versions').set_value(True)
        app.selectbox(key='trec_count').select(20)
        app.text_area[0].set_value(record['query'])
        app.button[0].click().run()
        assert not app.exception and not app.error
        result=app.session_state['trec_result']
        assert result['model']=='nemotron'
        assert set(result['comparisons'])=={'ettin68_fusion75','nemotron'}
        base=result['comparisons']['ettin68_fusion75']['results']
        assert [(p['document_id'],p['score']) for p in base]==list(zip(record['baseline_ids'][:20],record['baseline_scores'][:20]))
        rows=result['results'];trace=result['nemotron_trace']
        assert len(rows)==20 and len({p['document_id'] for p in rows})==20
        assert {p['document_id'] for p in rows}==set(record['baseline_ids'][:20])
        assert trace['api_calls']<=2 and trace['free_only']
        if not trace['fallback']:
            assert trace['reported_cost']==0
            assert all(p['score'] is None and p['score_kind']=='rank_only' for p in rows)
        else:
            assert [p['document_id'] for p in rows]==record['baseline_ids'][:20]
            assert app.warning
        report=dict(status='passed',actual_model_applied=not trace['fallback'],query_id='9',
            query=record['query'],baseline_ids_scores_exact=True,top20_membership_valid=True,
            trace=trace,observed_ids=[p['document_id'] for p in rows],
            observed_ids_match_saved_evaluation=[p['document_id'] for p in rows]==record['ranking_ids'][:20],
            timing_seconds=result['request_latency_seconds'],
            note='One real Streamlit submission, no full50 rerun. API order may vary; live query-text-seeded labels differ from benchmark query-ID labels.')
        out.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:report[k] for k in ['status','actual_model_applied','baseline_ids_scores_exact','trace','timing_seconds']},indent=2))
    finally:
        st.cache_resource.clear();gc.collect()


if __name__=='__main__':main()
