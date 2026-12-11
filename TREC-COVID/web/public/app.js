(() => {
  'use strict';
  const root = document.getElementById('custom-journal-search');
  const app = root.querySelector('.cp-app');
  const query = root.querySelector('#cp-query');
  const list = root.querySelector('.cp-list');
  const reader = root.querySelector('#cp-reader');
  const more = root.querySelector('.cp-more');
  const error = root.querySelector('#cp-query-error');
  const searchButton = root.querySelector('.cp-search');
  const announce = root.querySelector('#cp-announcement');
  const activity = root.querySelector('.cp-opening');
  const narrow = window.matchMedia('(max-width:720px)');
  const example = 'what evidence is there for dexamethasone as a treatment for COVID-19?';
  const state = {result:null, shown:5, reading:null, votes:{}, csrf:null,
    loading:false, ready:false, feedbackAvailable:true, voting:new Set(), notices:new Map()};
  const iconNames = new Set(['book-open','search','arrow-right','arrow-up-right','thumbs-up','thumbs-down','x','arrow-down','arrow-left']);
  const esc = text => String(text ?? '').replace(/[&<>"']/g,c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const icon = name => iconNames.has(name) ? `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><use href="/icons.svg#${name}"></use></svg>` : '';
  root.querySelectorAll('[data-icon]').forEach(el => {el.outerHTML=icon(el.dataset.icon);});
  const papers = () => state.result?.papers || [];
  const paperById = id => papers().find(p => p.id===id);

  async function api(path, payload) {
    const options = {credentials:'same-origin', cache:'no-store', headers:{Accept:'application/json'}};
    if (payload !== undefined) {
      options.method='POST';
      options.headers['Content-Type']='application/json';
      options.headers['X-CSRF-Token']=state.csrf;
      options.body=JSON.stringify(payload);
    }
    let response;
    try {response=await fetch(path, options);}
    catch (_) {throw new Error('The connection was interrupted. Reload the page to check for completed results before searching again.');}
    const data=await response.json();
    if (!response.ok) throw new Error(data.error || 'The request could not be completed. Please try again.');
    return data;
  }

  function highlight(text) {
    const terms=[...new Set((state.result?.query || '').toLowerCase().match(/[\p{L}\p{N}]+(?:-[\p{L}\p{N}]+)*/gu) || [])]
      .filter(t => t.length>2 && !new Set(['what','which','where','when','there','does','this','that','with','from','have','been','are','the','and','for','how','can']).has(t))
      .sort((a,b)=>b.length-a.length);
    if (!terms.length) return esc(text);
    const pattern=terms.map(t=>t.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|');
    const matches=String(text).matchAll(new RegExp(`\\b(?:${pattern})\\b`,'giu'));
    let out='', previous=0;
    for (const match of matches) {
      out+=esc(text.slice(previous,match.index))+'<mark>'+esc(match[0])+'</mark>';
      previous=match.index+match[0].length;
    }
    return out+esc(text.slice(previous));
  }

  function excerpt(paper) {
    const text=(paper.text || '').replace(/^(?:BACKGROUND(?: AND AIMS)?|Background):\s*/,'');
    if (!text) return 'No abstract is supplied in this collection.';
    return text.length<=260 ? text : text.slice(0,260).replace(/\s+\S*$/,'')+'…';
  }

  function abstractMarkup(text) {
    const parts=String(text).split(/(?=\b(?:BACKGROUND|METHODS|RESULTS|CONCLUSIONS|OBJECTIVE|OBJECTIVES|DESIGN|SETTING|PARTICIPANTS|INTERVENTIONS|FINDINGS|INTERPRETATION):)/g);
    return parts.filter(Boolean).map(part=>'<p>'+highlight(part)+'</p>').join('');
  }

  function feedbackMarkup(paper) {
    const id=paper.id, vote=state.votes[id], pending=state.voting.has(id);
    const disabled=!state.feedbackAvailable || pending;
    return `<div class="cp-votes" role="group" aria-label="Feedback for paper ${paper.rank}">
      <button class="cp-vote" type="button" data-vote="useful" data-id="${esc(id)}" aria-pressed="${vote==='useful'}" ${disabled||vote==='useful'?'disabled':''}>${icon('thumbs-up')}Useful</button>
      <button class="cp-vote" type="button" data-vote="not_useful" data-id="${esc(id)}" aria-pressed="${vote==='not_useful'}" ${disabled||vote==='not_useful'?'disabled':''}>${icon('thumbs-down')}Not useful</button>
      </div>`;
  }

  function renderList() {
    root.querySelector('.cp-results-grid').append(reader);
    list.innerHTML=papers().slice(0,state.shown).map(p=>{
      const selected=state.reading===p.id;
      return `<li class="cp-paper" data-id="${esc(p.id)}" ${selected?'aria-current="true"':''}><article aria-labelledby="cp-paper-${esc(p.id)}">
        <div class="cp-paper-head"><span class="cp-paper-rank">${String(p.rank).padStart(2,'0')}</span><h2 id="cp-paper-${esc(p.id)}"><button type="button" class="cp-paper-title" data-read="${esc(p.id)}" aria-expanded="${selected}" aria-controls="cp-reader">${esc(p.title || 'Untitled paper')}</button></h2></div>
        <p class="cp-paper-meta"><span>${esc(p.sourceLabel || 'TREC-COVID collection')}</span>${selected?'<span class="cp-reading-label">Reading</span>':''}</p>
        <p class="cp-excerpt">${highlight(excerpt(p))}</p>
        <div class="cp-actions"><div class="cp-links"><button type="button" class="cp-action" data-read="${esc(p.id)}" aria-expanded="${selected}" aria-controls="cp-reader">${icon('book-open')}${selected?'Close abstract':'Read abstract'}</button>${p.sourceUrl?`<a class="cp-action" href="${esc(p.sourceUrl)}" target="_blank" rel="noopener noreferrer">Source record ${icon('arrow-up-right')}</a>`:''}</div>${feedbackMarkup(p)}</div>
        <p class="cp-vote-notice" role="status">${esc(state.notices.get(p.id) || (!state.feedbackAvailable?'Feedback storage is temporarily unavailable.':state.votes[p.id]?'Feedback saved.':''))}</p>
        <div class="cp-reading-slot"></div></article></li>`;
    }).join('');
    const total=papers().length, count=Math.min(state.shown,total);
    root.querySelector('.cp-count').textContent=`Showing ${count} of ${total} ranked ${total===1?'paper':'papers'}`;
    more.hidden=count>=total;
    more.innerHTML=`Show ${Math.min(5,total-count)} more papers ${icon('arrow-down')}`;
    const end=root.querySelector('.cp-end');
    end.hidden=!more.hidden;
    end.textContent=total ? `All ${total} available ${total===1?'paper is':'papers are'} shown.` : 'No matching papers found. Try different words or a more descriptive question.';
  }

  function placeReader() {
    if (!state.reading) return;
    const row=Array.from(list.children).find(el=>el.dataset.id===state.reading);
    reader.style.marginTop='0';
    if (narrow.matches && row) row.querySelector('.cp-reading-slot').append(reader);
    else {
      root.querySelector('.cp-results-grid').append(reader);
      if (row) reader.style.marginTop=Math.max(0,row.getBoundingClientRect().top-list.getBoundingClientRect().top)+'px';
    }
  }

  function renderReader() {
    const p=paperById(state.reading);
    reader.hidden=!p;
    if (!p) {reader.innerHTML=''; return;}
    reader.innerHTML=`<div class="cp-reader-header"><h2>Abstract</h2><button class="cp-reader-close" type="button" data-close aria-label="Close abstract">${icon('x')}</button></div>
      <h3>${esc(p.title || 'Untitled paper')}</h3><p class="cp-reader-source">${esc(p.sourceLabel || 'TREC-COVID collection')}</p>
      <div class="cp-full-abstract">${abstractMarkup(p.text || 'No abstract is supplied in the dataset.')}</div>
      <div class="cp-reader-footer">${p.sourceUrl?`<a class="cp-action" href="${esc(p.sourceUrl)}" target="_blank" rel="noopener noreferrer">Open source record ${icon('arrow-up-right')}</a>`:''}
      <button class="cp-action" type="button" data-close>${icon('arrow-left')}Back to results</button>
      <details class="cp-record"><summary>Record details</summary><dl><dt>Paper ID</dt><dd>${esc(p.id)}</dd><dt>Collection</dt><dd>TREC-COVID</dd>${p.sourceUrl?`<dt>Source</dt><dd><a href="${esc(p.sourceUrl)}" target="_blank" rel="noopener noreferrer">${esc(p.sourceUrl)}</a></dd>`:''}</dl></details></div>`;
    placeReader();
  }

  function currency(value) {return value==null ? 'Not available' : '$'+Number(value).toFixed(6);}
  function updateQueryContext() {
    const label=root.querySelector('.cp-last-query');
    label.hidden=!state.result || query.value.trim()===state.result.query;
    label.textContent=state.result ? 'Last completed search: '+state.result.query : '';
  }

  function render() {
    const hasResult=Boolean(state.result);
    app.dataset.screen=hasResult?'results':'search';
    app.dataset.reader=String(Boolean(state.reading));
    app.dataset.layout='Side panel';
    root.querySelector('.cp-intro').hidden=hasResult;
    root.querySelector('.cp-example').hidden=hasResult;
    root.querySelector('.cp-results').hidden=!hasResult;
    root.querySelector('.cp-search-details').hidden=!hasResult;
    searchButton.disabled=state.loading || !state.ready;
    searchButton.setAttribute('aria-busy',String(state.loading));
    if (!hasResult) {reader.hidden=true;return;}
    renderList();renderReader();updateQueryContext();
    const r=state.result;
    root.querySelector('.cp-result-summary').textContent=`${Number(r.seconds).toFixed(2)} seconds`;
    const cache=root.querySelector('.cp-cache-note');
    cache.hidden=!r.cached;cache.textContent='Saved search results. No new API charge.';
    const fallback=root.querySelector('.cp-fallback-note');
    fallback.hidden=!r.fallback;fallback.textContent='Showing the local ranking because the final online ranking step was unavailable.';
    root.querySelector('.cp-search-details-body').innerHTML=`<p>Papers and indexes: PostgreSQL. One result per verified publication.</p>
      <p>The fixed search retrieves candidates, ranks up to 100 unique papers locally and reorders the top 20 online. Showing more papers does not repeat the search.</p>
      <p>${r.cached?'This request made no paid API call.':'Estimated API cost: '+esc(currency(r.cost_usd))+'. API attempts: '+r.api_calls+'. Corrective retry: '+(r.retried?'yes':'no')+'.'}</p>
      <p>Feedback is saved separately and does not change the ranking. This is a fixed research collection; relevance does not establish whether a scientific claim is true.</p>`;
  }

  async function startSearch(event) {
    event.preventDefault();
    if (state.loading || !state.ready) return;
    if (!query.value.trim()) {
      error.textContent='Enter a research question to search.';error.hidden=false;
      query.setAttribute('aria-invalid','true');query.focus();return;
    }
    error.hidden=true;query.removeAttribute('aria-invalid');
    state.loading=true;activity.hidden=false;activity.textContent='Searching the collection and ranking papers…';
    searchButton.disabled=true;searchButton.setAttribute('aria-busy','true');
    try {
      const response=await api('/api/search',{query:query.value});
      state.result=response.result;state.votes=response.votes;state.feedbackAvailable=response.feedback_available;
      state.shown=5;state.reading=null;state.notices.clear();
      announce.textContent=`Search complete. ${papers().length} ranked papers. Showing the first ${Math.min(5,papers().length)}.`;
    } catch (failure) {error.textContent=failure.message;error.hidden=false;}
    finally {state.loading=false;activity.hidden=true;render();}
  }

  function closeReader() {
    const id=state.reading;state.reading=null;render();
    list.querySelector(`[data-read="${CSS.escape(id)}"].cp-paper-title`)?.focus({preventScroll:true});
    announce.textContent='Abstract closed.';
  }

  async function saveVote(target) {
    const id=target.dataset.id, label=target.dataset.vote;
    const resultId=state.result.result_id;
    if (state.voting.has(id) || state.votes[id]===label) return;
    state.voting.add(id);state.notices.set(id,'Saving feedback…');render();
    try {
      const response=await api('/api/feedback',{result_id:resultId,paper_id:id,label});
      if (state.result?.result_id!==resultId) return;
      state.votes=response.votes;state.feedbackAvailable=response.feedback_available;
      state.notices.set(id,'Feedback saved.');announce.textContent='Feedback saved.';
    } catch (failure) {if (state.result?.result_id===resultId) {state.notices.set(id,failure.message);announce.textContent=failure.message;}}
    finally {state.voting.delete(id);if (state.result?.result_id!==resultId) return;render();
      const row=Array.from(list.children).find(el=>el.dataset.id===id);
      row?.querySelector(`[data-vote="${label==='useful'?'not_useful':'useful'}"]`)?.focus({preventScroll:true});}
  }

  root.querySelector('.cp-form').addEventListener('submit',startSearch);
  query.addEventListener('input',updateQueryContext);
  root.querySelectorAll('.cp-example-button').forEach(button=>button.addEventListener('click',()=>{query.value=button.dataset.exampleQuery||example;query.focus();error.hidden=true;query.removeAttribute('aria-invalid');}));
  root.querySelector('.cp-brand').addEventListener('click',()=>{
    if (state.loading) return;
    state.result=null;state.reading=null;query.value='';error.hidden=true;render();query.focus();window.scrollTo({top:0});
  });
  more.addEventListener('click',()=>{
    state.shown=Math.min(state.shown+5,papers().length);render();
    announce.textContent=`Showing ${state.shown} of ${papers().length} papers.`;
    if (more.hidden) list.lastElementChild?.querySelector('.cp-paper-title')?.focus({preventScroll:true});
  });
  root.addEventListener('click',event=>{
    const target=event.target.closest('[data-read],[data-vote],[data-close]');
    if (!target || !root.contains(target)) return;
    if (target.hasAttribute('data-close')) {closeReader();return;}
    if (target.hasAttribute('data-vote')) {saveVote(target);return;}
    const id=target.dataset.read;
    if (state.reading===id) {closeReader();return;}
    if (!paperById(id)) return;
    const triggerClass=target.classList.contains('cp-paper-title')?'.cp-paper-title':'.cp-action';
    state.reading=id;render();
    list.querySelector(`[data-read="${CSS.escape(id)}"]${triggerClass}`)?.focus({preventScroll:true});
    announce.textContent='Opened abstract: '+paperById(id).title;
  });
  root.addEventListener('keydown',event=>{if (event.key==='Escape' && state.reading){event.preventDefault();closeReader();}});
  narrow.addEventListener('change',placeReader);
  window.addEventListener('resize',placeReader);

  async function checkReady() {
    try {
      const health=await api('/api/status');
      if (health.phase==='preparing' || health.phase==='starting') {setTimeout(checkReady,1000);return;}
      state.ready=true;activity.hidden=true;render();
      if (health.phase==='unavailable') {error.textContent='The collection could not be prepared. Select Search to try again.';error.hidden=false;}
    } catch (failure) {error.textContent=failure.message;error.hidden=false;activity.hidden=true;}
  }

  async function boot() {
    render();
    try {
      const data=await api('/api/session');
      state.csrf=data.csrf;state.result=data.result;state.votes=data.votes;state.feedbackAvailable=data.feedback_available;
      if (data.result) query.value=data.result.query;
      if (['starting','preparing'].includes(data.health.phase)) {
        activity.hidden=false;activity.textContent='Preparing the collection…';checkReady();
      } else {state.ready=true;activity.hidden=true;}
      render();
    } catch (failure) {activity.hidden=true;error.textContent=failure.message;error.hidden=false;}
  }
  boot();
})();
