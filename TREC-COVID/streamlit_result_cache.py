"""Bounded, persistent complete-result cache around the unchanged search engine."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter,time

import haiku_live_client
from postgres_dataset import identity
from streamlit_haiku_engine import HaikuStreamlitSearch,LABELS,WARM_METHODS,ETTIN_METHODS,MINILM_BATCH_SIZE

ROOT=Path(__file__).resolve().parent
CACHE_PATH=ROOT/'.cache/search_results.sqlite3'
MAX_ENTRIES=100
MAX_BYTES=16*2**20


class ResultCache:
    def __init__(self,path,max_entries=MAX_ENTRIES,max_bytes=MAX_BYTES):
        self.path=Path(path);self.max_entries=max_entries;self.max_bytes=max_bytes
        if max_entries<1 or max_bytes<1:raise ValueError('Cache limits must be positive')

    def connect(self):
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        fd=os.open(self.path,os.O_CREAT|os.O_RDWR,0o600);os.close(fd)
        db=sqlite3.connect(self.path,timeout=5)
        db.execute('PRAGMA max_page_count=8192')  # <=32MiB DB file, including SQLite overhead.
        db.execute('CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, payload TEXT NOT NULL, bytes INTEGER NOT NULL, used INTEGER NOT NULL, created REAL NOT NULL)')
        return db

    def get(self,key):
        db=self.connect()
        try:
            with db:
                db.execute('BEGIN IMMEDIATE')
                row=db.execute('SELECT payload,created FROM entries WHERE key=?',(key,)).fetchone()
                if row is None:return None
                try:result=json.loads(row[0])
                except (ValueError,TypeError):
                    db.execute('DELETE FROM entries WHERE key=?',(key,));return None
                if not isinstance(result,dict) or not isinstance(result.get('results'),list):
                    db.execute('DELETE FROM entries WHERE key=?',(key,));return None
                seq=db.execute('SELECT COALESCE(MAX(used),0)+1 FROM entries').fetchone()[0]
                db.execute('UPDATE entries SET used=? WHERE key=?',(seq,key))
                return result,row[1]
        finally:db.close()

    def put(self,key,result):
        payload=json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        size=len(payload.encode())
        if size>self.max_bytes:return False
        db=self.connect()
        try:
            with db:
                db.execute('BEGIN IMMEDIATE')
                db.execute('DELETE FROM entries WHERE key=?',(key,))
                seq=db.execute('SELECT COALESCE(MAX(used),0)+1 FROM entries').fetchone()[0]
                while True:
                    count,total=db.execute('SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM entries').fetchone()
                    if count<self.max_entries and total+size<=self.max_bytes:break
                    db.execute('DELETE FROM entries WHERE key=(SELECT key FROM entries ORDER BY used,key LIMIT 1)')
                db.execute('INSERT INTO entries VALUES (?,?,?,?,?)',(key,payload,size,seq,time()))
            return True
        finally:db.close()


def asset_revision():
    """Conservative runtime/code/asset version; never scans keys or results caches."""
    files=set(ROOT.glob('*.py')) | set((ROOT.parent/'SciFact').glob('*.py'))
    folders=[ROOT/'data']
    folders += [ROOT/'results'/n for n in ['exploratory','rocchio','rocchio_filtered','bm25_rocchio',
        'interface_bm25_rocchio_assets','semantic_hybrid','tinybert_rerank']]
    for folder in folders:
        if folder.exists():files.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for name in ['cross_encoder_minilm','ettin32','ettin68','cross_encoder_tinybert']:
        folder=ROOT/'resource_pilots'/name
        files.update(folder.glob('model_manifest.json'))
        if (folder/'model').exists():files.update(p for p in (folder/'model').rglob('*') if p.is_file())
    files.update(ROOT/'results/ndcg_improvement'/n for n in ['selected_lexical.joblib','lexical_summary.json'])
    files.add(ROOT/'data/raw/corpus.jsonl')
    files.update((ROOT.parent/'SciFact/results/optional_extensions_dev').glob('protocol.json'))
    files.update(ROOT.glob('requirements*.txt'))
    stamps=[]
    for path in sorted(files):
        stat=path.stat();stamps.append((str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino))
    config=dict(format_version=1,files=stamps,model=haiku_live_client.MODEL,
        api_version=haiku_live_client.API_VERSION,prompt=haiku_live_client.SYSTEM,minilm_batch=MINILM_BATCH_SIZE)
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()


class CachedSearch(HaikuStreamlitSearch):
    def __init__(self,cache_path=None):
        super().__init__();self.result_store=ResultCache(cache_path if cache_path is not None else CACHE_PATH)

    def _result_revision(self,name,compare,use_postgres):
        data=None
        database=name in ETTIN_METHODS or name in {'nemotron','minilm_haiku'} or (use_postgres and not compare and name in WARM_METHODS)
        if database:
            #Only a small manifest/version read. Never return cached records from an
            #unverified DB revision, even if an old disk entry still exists.
            with self.database_records.snapshot() as version:data=identity(version)
        return asset_revision(),data

    def search(self,name,query,top_k,compare_versions=False,use_inverted=True,use_postgres=True):
        if name not in set(LABELS.values()):raise ValueError('Unknown search version')
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a scientific query')
        if type(top_k) is not int or top_k not in (5,10,20):raise ValueError('Choose5,10 or20 results')
        if any(type(v) is not bool for v in (compare_versions,use_inverted,use_postgres)):raise ValueError('Search options must be booleans')
        tick=perf_counter();query=query.strip()
        with self.lock:
            revision=self._result_revision(name,compare_versions,use_postgres)
            key=hashlib.sha256(json.dumps([revision,name,query,top_k,compare_versions,use_inverted,use_postgres],sort_keys=True).encode()).hexdigest()
            available=True
            try:cached=self.result_store.get(key)
            except (OSError,sqlite3.Error):cached=None;available=False
            if cached is not None:
                result,created=cached
                original=result['request_latency_seconds']
                result['result_cache']=dict(hit=True,stored=True,created=created,original_request_seconds=original,
                    current_api_calls=0,current_api_cost_usd='0')
                result['request_latency_seconds']=perf_counter()-tick
                return result
            fixed=name in ETTIN_METHODS or name in {'nemotron','minilm_haiku'}
            if name in WARM_METHODS and (fixed or not compare_versions):
                self.prepare(name,use_inverted=use_inverted,use_postgres=use_postgres)
            result=super().search(name,query,top_k,compare_versions,use_inverted,use_postgres)
            result['request_latency_seconds']=perf_counter()-tick
            success=not any(result.get(n,{}).get('fallback',False) for n in ['haiku_trace','nemotron_trace'])
            stored=False
            if available and success and revision==self._result_revision(name,compare_versions,use_postgres):
                try:stored=self.result_store.put(key,result)
                except (OSError,sqlite3.Error,TypeError,ValueError):pass
            result['result_cache']=dict(hit=False,stored=stored)
            return result
