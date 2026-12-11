"""Validate candidate containment and retain actual query/paper explanations."""
import csv
import json
from pathlib import Path
from postgres_search import ROOT,connect

OUT=ROOT/'results/postgres_full'

if __name__=='__main__':
    conn=connect()
    queries=[json.loads(line) for line in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()];queries.sort(key=lambda q:int(q['_id']))
    coverage=[];forms={}
    for q in queries:
        form=conn.execute("SELECT lab.make_query(%s,'or')::text,lab.make_query(%s,'and')::text",(q['text'],q['text'])).fetchone()
        invalid=conn.execute('''WITH q AS MATERIALIZED(SELECT lab.make_query(%s,'and') AS a,lab.make_query(%s,'or') AS b)
            SELECT count(*) FROM lab.papers CROSS JOIN q WHERE search_vector @@ q.a AND NOT(search_vector @@ q.b)''',(q['text'],q['text'])).fetchone()[0]
        assert invalid==0
        forms[q['_id']]=dict(text=q['text'],or_query=form[0],and_query=form[1])
        coverage.append(dict(query_id=q['_id'],and_matches_excluded_by_or=invalid))
    ranked={m:json.loads((OUT/m/'rankings.json').read_text()) for m in ['pg_or','pg_and','bm25_inverted']}
    judgments={}
    with (ROOT/'data/raw/qrels/test.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            grade=int(r['score'])
            if grade>=0:judgments[(r['query-id'],r['corpus-id'])]=grade
    evaluation=json.loads((OUT/'evaluation.json').read_text())
    selected={'20','46'}
    for mode in ['pg_or','pg_and']:
        for kind in ['largest_ndcg_gains','largest_ndcg_drops']:
            selected.add(evaluation['versus_bm25'][mode][kind][0]['query_id'])
    examples=[]
    for qid in sorted(selected,key=int):
        q=next(q for q in queries if q['_id']==qid);terms=conn.execute("SELECT tsvector_to_array(to_tsvector('english',%s))",(q['text'],)).fetchone()[0]
        methods={}
        for method in ranked:
            top=[]
            for rank,(doc,score) in enumerate(ranked[method][qid][:3],1):
                title,length=conn.execute('SELECT title,length(abstract) FROM lab.papers WHERE paper_id=%s',(doc,)).fetchone()
                hits=conn.execute('''SELECT u.lexeme,cardinality(u.positions) FROM lab.papers p
                    CROSS JOIN LATERAL unnest(p.search_vector) AS u
                    WHERE p.paper_id=%s AND u.lexeme=ANY(%s) ORDER BY u.lexeme''',(doc,terms)).fetchall()
                top.append(dict(rank=rank,document_id=doc,title=title,score=score,
                    supplied_grade=judgments.get((qid,doc)),abstract_characters=length,
                    matching_lexeme_position_counts=dict(hits)))
            methods[method]=dict(metrics=evaluation['per_query'][method][qid],top3=top)
        examples.append(dict(query_id=qid,query_forms=forms[qid],methods=methods))
    pilot=conn.info.dbname
    conn.close()
    pilot_conn=connect('search_bench_eng31_pilot')
    pilot_count=pilot_conn.execute('SELECT count(*) FROM pilot.papers').fetchone()[0];assert pilot_count==1000;pilot_conn.close()
    (OUT/'examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
    (OUT/'matching_validation.json').write_text(json.dumps(dict(all_50_and_candidate_sets_contained_in_or=True,
        checks=coverage,query_forms=forms,pilot_database_preserved_rows=pilot_count),indent=2)+'\n')
    print('All AND candidate sets are contained in OR; pilot database retained; examples saved',flush=True)
