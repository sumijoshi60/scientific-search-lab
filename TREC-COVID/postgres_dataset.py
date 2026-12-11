"""Canonical database-record identity, independent of the original import file."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILT = ROOT/'data/index/postgres_built_v1'
REPORT = ROOT/'results/postgres_index_build'


def canonical_record(row):
    return (json.dumps([row['source_row'],row['_id'],row['title'],row['text'],row['metadata']],
                       sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()


def identity(version):
    return {key:version[key] for key in ('content_sha256','ordered_ids_sha256','documents','revision')}


class DatasetDigest:
    def __init__(self):
        self.content=hashlib.sha256();self.ids=hashlib.sha256(b'[');self.count=0

    def add(self,row):
        if row['source_row'] != self.count+1:
            raise ValueError('Database source-row order is not contiguous')
        self.content.update(canonical_record(row))
        if self.count:self.ids.update(b',')
        self.ids.update(json.dumps(row['_id'],separators=(',',':')).encode())
        self.count+=1

    def result(self):
        ids=self.ids.copy();ids.update(b']')
        return dict(content_sha256=self.content.hexdigest(),ordered_ids_sha256=ids.hexdigest(),documents=self.count)
