"""Local user judgments, separate from official qrels, rankings and result cache."""
from datetime import datetime,timezone
import os
from pathlib import Path
import sqlite3

FEEDBACK_PATH=Path(__file__).resolve().parent/'.feedback/usefulness.sqlite3'


class FeedbackStore:
    def __init__(self,path=None):self.path=Path(path) if path is not None else FEEDBACK_PATH

    def connect(self):
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        fd=os.open(self.path,os.O_CREAT|os.O_RDWR,0o600);os.close(fd)
        db=sqlite3.connect(self.path,timeout=5)
        try:
            db.execute('''CREATE TABLE IF NOT EXISTS usefulness_events (
                id INTEGER PRIMARY KEY, created_utc TEXT NOT NULL, session_id TEXT NOT NULL,
                query TEXT NOT NULL, paper_id TEXT NOT NULL, label TEXT NOT NULL CHECK(label IN ('useful','not_useful')),
                search_model TEXT NOT NULL, display_model TEXT NOT NULL, displayed_rank INTEGER NOT NULL,
                result_context TEXT NOT NULL, cached_result INTEGER NOT NULL CHECK(cached_result IN (0,1)))''')
            db.execute('CREATE INDEX IF NOT EXISTS feedback_lookup ON usefulness_events(session_id,query,paper_id,id)')
            return db
        except BaseException:db.close();raise

    def latest(self,session_id,query):
        db=self.connect()
        try:
            rows=db.execute('SELECT paper_id,label FROM usefulness_events WHERE session_id=? AND query=? ORDER BY id',
                (session_id,query.strip())).fetchall()
            return dict(rows)
        finally:db.close()

    def record(self,*,session_id,query,paper_id,label,search_model,display_model,displayed_rank,result_context,cached_result):
        fields=[session_id,query,paper_id,search_model,display_model,result_context]
        if any(not isinstance(x,str) or not x.strip() for x in fields):raise ValueError('Feedback context must be nonempty')
        if label not in {'useful','not_useful'}:raise ValueError('Unknown usefulness label')
        if type(displayed_rank) is not int or displayed_rank<1:raise ValueError('Feedback rank must be positive')
        if type(cached_result) is not bool:raise ValueError('Cache provenance must be boolean')
        query=query.strip();db=self.connect()
        try:
            with db:
                db.execute('BEGIN IMMEDIATE')
                row=db.execute('SELECT label FROM usefulness_events WHERE session_id=? AND query=? AND paper_id=? ORDER BY id DESC LIMIT 1',
                    (session_id,query,paper_id)).fetchone()
                if row is not None and row[0]==label:return False
                db.execute('INSERT INTO usefulness_events(created_utc,session_id,query,paper_id,label,search_model,display_model,displayed_rank,result_context,cached_result) VALUES (?,?,?,?,?,?,?,?,?,?)',
                    (datetime.now(timezone.utc).isoformat(),session_id,query,paper_id,label,search_model,display_model,
                     displayed_rank,result_context,int(cached_result)))
            return True
        finally:db.close()
