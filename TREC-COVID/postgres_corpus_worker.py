"""Database-only snapshot scanning and lookup in the existing driver environment."""
import json
import sys

from postgres_record_worker import RecordStore


class CorpusStore(RecordStore):
    def begin(self):
        version=super().begin()
        checksum=self.conn.execute('SELECT content_sha256 FROM lab.corpus_manifest WHERE singleton').fetchone()[0]
        if not checksum:raise ValueError('Database content fingerprint is not ready')
        return dict(version,content_sha256=checksum)

    def scan(self,after,limit):
        if not self.active:raise ValueError('No database snapshot is open')
        if not isinstance(after,int) or after<0 or not isinstance(limit,int) or not 1<=limit<=1000:
            raise ValueError('Invalid database batch request')
        rows=self.conn.execute('SELECT source_row,paper_id,title,abstract,metadata FROM lab.papers '
            'WHERE source_row>%s ORDER BY source_row LIMIT %s',(after,limit)).fetchall()
        return [dict(source_row=r,_id=d,title=t,text=a,metadata=m) for r,d,t,a,m in rows]


def main():
    store=CorpusStore()
    try:
        for line in sys.stdin:
            request=json.loads(line)
            try:
                op=request['operation']
                if op=='begin':result=store.begin()
                elif op=='scan':result=store.scan(request['after'],request.get('limit',256))
                elif op=='fetch':result=store.fetch(request['ids'])
                elif op=='finish':result=store.finish(request.get('commit',True))
                else:raise ValueError('Unknown corpus operation')
                response=dict(id=request['id'],ok=True,result=result)
            except Exception as error:
                try:store.finish(False)
                except Exception:store.close();store.conn=None
                response=dict(id=request['id'],ok=False,error=type(error).__name__+': '+str(error))
            print(json.dumps(response,ensure_ascii=False),flush=True)
    finally:store.close()


if __name__=='__main__':main()
