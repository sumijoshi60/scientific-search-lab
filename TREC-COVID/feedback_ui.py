"""Paper-level feedback widgets; never invoke retrieval, ranking or APIs."""
import hashlib
import json
import sqlite3
from uuid import uuid4
import streamlit as st
from feedback_store import FeedbackStore


@st.cache_resource(show_spinner=False)
def get_feedback_store():return FeedbackStore()


def load_feedback(result):
    session=st.session_state.setdefault('trec_feedback_session',str(uuid4()))
    try:
        st.session_state['_trec_feedback_votes']=get_feedback_store().latest(session,result['query'])
        st.session_state['_trec_feedback_available']=True
    except (OSError,sqlite3.Error):
        st.session_state['_trec_feedback_votes']={};st.session_state['_trec_feedback_available']=False


def save_feedback(payload):
    st.session_state['_trec_feedback_action']=True
    try:
        get_feedback_store().record(session_id=st.session_state['trec_feedback_session'],**payload)
        st.session_state['_trec_feedback_notice']=dict(query=payload['query'],paper_id=payload['paper_id'],error=False)
    except (OSError,sqlite3.Error,ValueError):
        st.session_state['_trec_feedback_notice']=dict(query=payload['query'],paper_id=payload['paper_id'],error=True)


def render_feedback(paper,result,display_model,context):
    current=st.session_state.get('_trec_feedback_votes',{}).get(paper['document_id'])
    available=st.session_state.get('_trec_feedback_available',False)
    payload=dict(query=result['query'],paper_id=paper['document_id'],search_model=result['model'],
        display_model=display_model,displayed_rank=int(paper['rank']),result_context=context,
        cached_result=bool(result.get('result_cache',{}).get('hit',False)))
    identity=hashlib.sha256(json.dumps([context,paper['document_id']],ensure_ascii=False).encode()).hexdigest()
    useful,not_useful=st.columns(2)
    for column,label,title in [(useful,'useful','Useful'),(not_useful,'not_useful','Not useful')]:
        with column:
            st.button(title,key='trec_feedback_'+identity+'_'+label,type='primary' if current==label else 'secondary',
                disabled=not available or current==label,on_click=save_feedback,args=(dict(payload,label=label),))
    notice=st.session_state.get('_trec_feedback_notice',{})
    if notice.get('query')==result['query'] and notice.get('paper_id')==paper['document_id'] and notice.get('error'):
        st.warning('Feedback could not be saved. Please try again.')
    elif current:
        st.caption('Saved feedback: '+('Useful' if current=='useful' else 'Not useful'))
    elif not available:st.caption('Feedback storage is temporarily unavailable.')


def group_context(result,papers,display_model):
    value=dict(query=result['query'],search_model=result['model'],display_model=display_model,
        papers=[(p['document_id'],p['rank'],p.get('score')) for p in papers],
        prompt_version=result.get('haiku_trace',{}).get('prompt_version'))
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()
