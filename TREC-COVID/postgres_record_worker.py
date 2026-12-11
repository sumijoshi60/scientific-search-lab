"""Read-only JSONL record service in the isolated psycopg environment."""
import json
import sys
from time import perf_counter

from postgres_search import connect


class RecordStore:
    def __init__(self):
        self.conn = None
        self.active = False
        self.memo = {}
        self.calls = 0
        self.seconds = 0

    def begin(self):
        if self.active:
            raise ValueError('A record snapshot is already open')
        if self.conn is None or self.conn.closed:
            self.conn = connect()
            self.conn.execute('SET ROLE search_bench_reader')
            self.conn.execute('SET default_transaction_read_only=on')
        self.conn.execute('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY')
        self.active = True
        self.memo = {}; self.calls = 0; self.seconds = 0
        row = self.conn.execute('SELECT corpus_sha256,ordered_ids_sha256,documents,revision,verified_revision '
                                'FROM lab.corpus_manifest WHERE singleton').fetchone()
        if row is None or row[2] != 171332 or row[3] != row[4]:
            self.finish(False)
            raise ValueError('PostgreSQL corpus changed; revalidate it against the frozen indexes before searching')
        return dict(corpus_sha256=row[0],ordered_ids_sha256=row[1],documents=row[2],revision=row[3])

    def fetch(self, ids):
        if not self.active:
            raise ValueError('No record snapshot is open')
        if not isinstance(ids,list) or len(ids)>1000 or any(not isinstance(d,str) for d in ids):
            raise ValueError('Expected at most 1,000 paper IDs')
        missing = list(dict.fromkeys(d for d in ids if d not in self.memo))
        if missing:
            tick = perf_counter()
            rows = self.conn.execute('SELECT paper_id,title,abstract,metadata FROM lab.papers WHERE paper_id=ANY(%s)',
                                     (missing,)).fetchall()
            self.seconds += perf_counter()-tick; self.calls += 1
            found = {d:dict(document_id=d,title=t,text=a,metadata=m) for d,t,a,m in rows}
            if set(found) != set(missing):
                raise ValueError('A ranked paper is missing from PostgreSQL')
            self.memo.update(found)
        return [self.memo[d] for d in ids]

    def finish(self, commit=True):
        stats = dict(sql_calls=self.calls,sql_seconds=self.seconds,unique_papers=len(self.memo))
        if self.active:
            self.active = False
            self.conn.execute('COMMIT' if commit else 'ROLLBACK')
        self.memo = {}
        return stats

    def close(self):
        if self.conn is not None:
            self.conn.close()


def main():
    store = RecordStore()
    try:
        for line in sys.stdin:
            request = json.loads(line)
            try:
                op = request['operation']
                if op == 'begin': result = store.begin()
                elif op == 'fetch': result = store.fetch(request['ids'])
                elif op == 'finish': result = store.finish(request.get('commit',True))
                else: raise ValueError('Unknown record operation')
                response = dict(id=request['id'],ok=True,result=result)
            except Exception as error:
                try: store.finish(False)
                except Exception: store.close(); store.conn=None
                response = dict(id=request['id'],ok=False,error=type(error).__name__+': '+str(error))
            print(json.dumps(response,ensure_ascii=False),flush=True)
    finally:
        store.close()


if __name__ == '__main__':
    main()
