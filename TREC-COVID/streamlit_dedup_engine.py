"""Publication-unique alternative with its own cache identity; old routes delegate."""
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from haiku_live_client import HaikuUnavailable
from persistent_neural_client import file_signature
from postgres_dataset import identity
from publication_dedup_search import PublicationDedupSearch
from streamlit_haiku_engine import MINILM_BATCH_SIZE
from streamlit_result_cache import CachedSearch, asset_revision
from streamlit_result_cache import LABELS as OLD_LABELS, WARM_METHODS as OLD_WARM, ETTIN_METHODS
from streamlit_warm_engine import LOAD_QUERY, PRACTICE_QUERY

ROOT = Path(__file__).resolve().parent
GROUPS_PATH = ROOT/'results/publication_dedup_v1/grouping_v2/groups.json'
CACHE_NAMESPACE = 'publication_unique_v2'
METHOD = 'minilm_haiku_unique'
LABEL = 'BM25 + MiniLM + Haiku — unique papers'
LABELS = dict(OLD_LABELS)
LABELS[LABEL] = METHOD
WARM_METHODS = OLD_WARM | {METHOD}


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


class DedupCachedSearch(CachedSearch):
    def __init__(self, cache_path=None, groups_path=None):
        super().__init__(cache_path=cache_path)
        self.groups_path = Path(groups_path) if groups_path else GROUPS_PATH
        self.publication_groups = None
        self.publication_groups_stamp = None
        self.dedup_engine = None
        self.dedup_assets = None
        self.dedup_ready = None

    def _ensure_groups(self):
        stamp = (_stamp(self.groups_path), _stamp(self.groups_path.with_name('manifest.json')))
        if self.publication_groups is None or stamp != self.publication_groups_stamp:
            from publication_identity import PublicationGroups
            self.publication_groups = PublicationGroups.load(self.groups_path)
            self.publication_groups_stamp = stamp
        return self.publication_groups

    def _ensure_dedup(self):
        groups = self._ensure_groups()
        # Both dropdown versions share one MiniLM worker. Selecting the new
        # route must not leave a second PyTorch model resident on this Mac.
        self._ensure_minilm()
        assets = (groups.revision, self.minilm_assets, file_signature([ROOT/n for n in [
            'publication_dedup_search.py', 'publication_identity.py', 'streamlit_dedup_engine.py',
            'quality_experiment_search.py', 'quality_model_worker.py', 'quality_cross_encoder.py',
            'resource_pilots/cross_encoder_minilm/model_manifest.json',
            'results/ndcg_improvement/selected_lexical.joblib', 'results/ndcg_improvement/lexical_summary.json']]))
        if self.dedup_engine is None or self.dedup_assets != assets:
            if self.dedup_engine is not None:
                self.dedup_engine.close()
            self.dedup_engine = PublicationDedupSearch(groups=groups, minilm_batch_size=MINILM_BATCH_SIZE)
            self.dedup_engine.minilm.close()
            self.dedup_engine.minilm = self.minilm_engine.minilm
            self.dedup_assets = assets
            self.dedup_ready = None

    def _dedup_ready_key(self):
        worker = self.dedup_engine.minilm
        process = worker.state.get('process')
        if process is None or process.poll() is not None:
            return None
        return self.dedup_assets, process.pid, worker.state.get('revision')

    def prepare(self, name, use_inverted=True, use_postgres=True):
        if name != METHOD:
            return super().prepare(name, use_inverted, use_postgres)
        with self.lock:
            try:
                self.haiku_client.prepare()
            except HaikuUnavailable:
                pass
            self._ensure_dedup()
            key = self._dedup_ready_key()
            if key is not None and self.dedup_ready is not None and self.dedup_ready[0] == key:
                return dict(self.dedup_ready[1], performed=False)
            tick = perf_counter()
            self.dedup_engine.search(LOAD_QUERY, 'minilm', 100)
            load = perf_counter()-tick
            tick = perf_counter()
            self.dedup_engine.search(PRACTICE_QUERY, 'minilm', 100)
            warm = perf_counter()-tick
            key = self._dedup_ready_key()
            if key is None:
                raise ValueError('MiniLM worker stopped during unique-paper preparation')
            report = dict(method=name, status='ready', preparation_seconds=load+warm,
                extra_warmup_seconds=warm, load_and_first_pass_seconds=load, internal_requests=2,
                index_source='postgres', group_map_revision=self.publication_groups.revision)
            self.dedup_ready = key, report
            return dict(report, performed=True)

    def _result_revision(self, name, compare, use_postgres):
        if name != METHOD:
            return super()._result_revision(name, compare, use_postgres)
        groups = self._ensure_groups()
        with self.database_records.snapshot() as version:
            data = identity(version)
        return asset_revision(), data, groups.revision

    def _unique_rows(self, rows, top_k):
        groups = self.publication_groups
        kept, seen = [], set()
        for row in rows:
            group = groups.group_for(row['document_id'])
            if group in seen:
                continue
            seen.add(group)
            kept.append(dict(row, rank=len(kept)+1, publication_group=group,
                             publication_aliases=list(groups.aliases(row['document_id']))))
            if len(kept) == top_k:
                break
        return kept

    def _unique_haiku_search(self, query, top_k, compare):
        tick = perf_counter()
        self._ensure_dedup()
        base = self.dedup_engine.search(query, 'minilm', 100)
        baseline_seconds = perf_counter()-tick
        original = base['ranking_ids']
        if len(original) == 100:
            output = self.haiku_client.rerank(base['query'], base['results'])
            ids, trace = output['ranking_ids'], output['trace']
            if len(ids) != 100 or len(set(ids)) != 100 or set(ids) != set(original) or ids[20:] != original[20:]:
                raise ValueError('Haiku changed unique candidate identity or ranks 21–100')
            if trace['fallback'] and ids != original:
                raise ValueError('Fallback must retain the entire unique MiniLM ordering')
        else:
            ids = original
            trace = dict(fallback=True, status='insufficient_unique_candidates', api_calls=0, retried=False,
                validation_attempts=[], estimated_cost_usd='0', known_cost_usd='0', seconds=0.,
                reason='Fewer than 100 unique matching publications were available; kept MiniLM results without a paid call.')
        lookup = {p['document_id']: p for p in base['results']}
        ordered = [dict(lookup[d], minilm_rank=lookup[d]['rank']) for d in ids]
        if not trace['fallback']:
            ordered = [dict(p, score=None, score_kind='rank_only') for p in ordered]
        papers = self._unique_rows(ordered, top_k)
        score_label = 'MiniLM relevance logit (fallback)' if trace['fallback'] else 'Haiku order (no numeric confidence)'
        dedup_trace = dict(base['dedup_trace'], final_duplicate_records_removed=len(ordered)-len(self._unique_rows(ordered, len(ordered))))
        result = dict(query=base['query'], model=METHOD, results=papers, score_label=score_label,
            comparison_requested=compare, paper_store='postgres', index_source='postgres', bm25_backend='multifield',
            experimental=True, candidate_count=len(original), haiku_trace=trace, publication_dedup=dedup_trace,
            baseline_request_seconds=baseline_seconds, request_latency_seconds=perf_counter()-tick,
            stage_rankings=dict(base['stage_rankings'], haiku=ids))
        if compare:
            result['comparisons'] = {'minilm_unique': dict(results=self._unique_rows(base['results'], top_k),
                score_label='MiniLM relevance logit'), METHOD: dict(results=papers, score_label=score_label)}
        return result

    def search(self, name, query, top_k, compare_versions=False, use_inverted=True, use_postgres=True):
        if name != METHOD:
            return super().search(name, query, top_k, compare_versions, use_inverted, use_postgres)
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Enter a scientific query')
        if type(top_k) is not int or top_k not in (5, 10, 20, 100):
            raise ValueError('Choose 5, 10, 20 or 100 results')
        if any(type(v) is not bool for v in (compare_versions, use_inverted, use_postgres)):
            raise ValueError('Search options must be booleans')
        query = query.strip()
        tick = perf_counter()
        with self.lock:
            revision = self._result_revision(name, compare_versions, use_postgres)
            key = hashlib.sha256(json.dumps([CACHE_NAMESPACE, revision, name, query, top_k,
                compare_versions, use_inverted, use_postgres], sort_keys=True).encode()).hexdigest()
            available = True
            try:
                cached = self.result_store.get(key)
            except (OSError, sqlite3.Error):
                cached, available = None, False
            if cached is not None:
                result, created = cached
                expected = self._unique_rows(result['results'], len(result['results']))
                if expected == result['results']:
                    result['result_cache'] = dict(hit=True, stored=True, created=created,
                        original_request_seconds=result['request_latency_seconds'], current_api_calls=0, current_api_cost_usd='0')
                    result['request_latency_seconds'] = perf_counter()-tick
                    return result
            self.prepare(name, use_inverted, use_postgres)
            result = self._unique_haiku_search(query, top_k, compare_versions)
            result['request_latency_seconds'] = perf_counter()-tick
            stored = False
            if available and not result['haiku_trace']['fallback'] and revision == self._result_revision(name, compare_versions, use_postgres):
                try:
                    stored = self.result_store.put(key, result)
                except (OSError, sqlite3.Error, TypeError, ValueError):
                    pass
            result['result_cache'] = dict(hit=False, stored=stored)
            return result

    def normal_search(self, name, query, top_k=10, use_inverted=True, use_postgres=True):
        if name != METHOD:
            return super().normal_search(name, query, top_k, use_inverted, use_postgres)
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError('Choose 1–100 results')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Enter a scientific query')
        with self.lock:
            return self._unique_haiku_search(query.strip(), top_k, False)

    def close(self):
        if self.dedup_engine is not None:
            self.dedup_engine.close()
        super().close()
