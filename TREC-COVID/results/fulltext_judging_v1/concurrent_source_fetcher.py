"""Thread coordination for the public source collector; no work on import."""
from __future__ import annotations

from datetime import datetime, timezone
import threading
import time
from urllib.request import build_opener

import retrieve_sources as base


class CollectionCancelled(BaseException):
    """Stop queued I/O without saving a false unavailable checkpoint."""


class GlobalRequestGate:
    """Serialize request-start permits while allowing in-flight I/O to overlap.

    A Retry-After response defers every host and worker, including redirects.
    Condition waits release the mutex and are notified whenever cooldown changes.
    """
    def __init__(self, interval=base.MIN_REQUEST_INTERVAL):
        if interval < base.MIN_REQUEST_INTERVAL:
            raise ValueError('Global interval cannot be less than 0.55 seconds')
        self.interval = interval
        self.condition = threading.Condition()
        self.last_start = float('-inf')
        self.cooldown_until = 0.0
        self.starts = 0
        self.cooldowns = 0
        self.cancelled = False

    def start(self):
        with self.condition:
            while True:
                if self.cancelled:
                    raise CollectionCancelled()
                now = time.monotonic()
                ready = max(self.last_start + self.interval, self.cooldown_until)
                if now >= ready:
                    self.last_start = now
                    self.starts += 1
                    return now
                self.condition.wait(timeout=ready - now)

    def defer(self, seconds):
        if seconds <= 0:
            return
        with self.condition:
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + seconds)
            self.cooldowns += 1
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return dict(request_starts=self.starts, cooldown_events=self.cooldowns,
                        global_cooldown_remaining_seconds=max(0.0, self.cooldown_until - time.monotonic()),
                        minimum_request_start_interval_seconds=self.interval)

    def cancel(self):
        with self.condition:
            self.cancelled = True
            self.condition.notify_all()


class RequestCoordinator:
    def __init__(self):
        self.gate = GlobalRequestGate()
        self.registry_lock = threading.Lock()
        self.url_locks = {}

    def lock_for(self, url):
        with self.registry_lock:
            return self.url_locks.setdefault(url, threading.Lock())

    def honor_cached_retry_after(self, response):
        if response.get('http_status') != 429:
            return
        for attempt in response.get('attempts', []):
            delay = attempt.get('retry_after_seconds')
            timestamp = attempt.get('completed_utc')
            if delay is None or not timestamp:
                continue
            try:
                completed = datetime.fromisoformat(timestamp).timestamp()
                remaining = completed + float(delay) - datetime.now(timezone.utc).timestamp()
            except (TypeError, ValueError, OverflowError):
                continue
            self.gate.defer(remaining)


class GatedOfficialRedirects(base.OfficialRedirects):
    def __init__(self, gate):
        super().__init__()
        self.gate = gate

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if request is not None:
            self.gate.start()
        return request


class ConcurrentFetcher(base.Fetcher):
    """One Fetcher/opener per worker, shared gate and exact-URL cache locks."""
    def __init__(self, coordinator):
        self.coordinator = coordinator
        super().__init__(request_gate=coordinator.gate)
        self.opener = build_opener(GatedOfficialRedirects(coordinator.gate))

    def get(self, url, purpose='metadata'):
        with self.coordinator.lock_for(url):
            try:
                response = super().get(url, purpose=purpose)
                self.coordinator.honor_cached_retry_after(response)
                return response
            finally:
                # The shared gate owns cross-paper cooldowns. Do not let the
                # sequential Fetcher's bounded per-host early-exit convert later
                # queued papers into unattempted failures during a long cooldown.
                self.host_not_before.clear()
