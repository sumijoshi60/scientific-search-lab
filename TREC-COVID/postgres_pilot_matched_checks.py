"""Read-only matched-term workload so empty-result timings are not overstated."""
import json
from time import perf_counter
from postgres_pilot import OUT,MemorySampler,sql,literal,search,search_query,save,summary

if __name__=='__main__':
    if (OUT/'matched_checks.json').exists():raise SystemExit('Matched-query report already exists')
    words=['disease','patients','study','protein','cells','virus','inflammation','cancer','treatment','infection']
    records=[];examples=[];counts={}
    with MemorySampler() as memory:
        for word in words:
            counts[word]=int(sql(f"SELECT count(*) FROM pilot.papers WHERE search_vector @@ plainto_tsquery('english',{literal(word)});").strip())
            assert counts[word]>0,'Matched workload must contain hits'
        for round_number in range(3):
            for word in words:
                tick=perf_counter();rows=search(word);ms=(perf_counter()-tick)*1000
                assert rows and len(rows)==min(10,counts[word])
                assert all(rows[i]['score']>=rows[i+1]['score'] for i in range(len(rows)-1))
                plan=json.loads(sql('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+search_query(word)+';'))[0]
                records.append(dict(round=round_number+1,query=word,candidates=counts[word],client_psql_ms=ms,
                    server_execution_ms=plan['Execution Time'],plan=plan))
                if round_number==0:examples.append(dict(query=word,top_results=[{k:v for k,v in r.items() if k!='abstract'} for r in rows[:3]]))
    settings=json.loads(sql("SELECT json_object_agg(name,json_build_object('value',current_setting(name),'raw_setting',setting,'unit',unit)) FROM pg_settings WHERE name IN ('shared_buffers','work_mem','maintenance_work_mem','max_connections','max_parallel_workers_per_gather','listen_addresses','jit','server_version');"))
    result=dict(candidates=counts,records=records,examples=examples,settings=settings,
        client_timings=summary([r['client_psql_ms'] for r in records]),
        server_timings=summary([r['server_execution_ms'] for r in records]),
        memory_samples=memory.samples,peak_sum_process_rss_bytes=max(s['total_rss_bytes'] for s in memory.samples),
        limit='Read-only 1000-paper matching-term workload. RSS sum includes shared mappings and can miss short-lived peaks; client includes a new psql process each request.')
    save('matched_checks.json',result)
    print(json.dumps({k:result[k] for k in ['candidates','client_timings','server_timings','peak_sum_process_rss_bytes']},indent=2))
