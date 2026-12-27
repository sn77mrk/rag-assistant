"""In-process TTL + LRU cache for answers (one process; swap for Redis when running several workers)."""
from __future__ import annotations

import time
from collections import OrderedDict
from threading import Lock
from typing import Any


class TTLCache:
    def __init__(self, max_items: int = 1024, ttl_s: float = 600):
        self.max_items, self.ttl_s = max_items, ttl_s
        self._d: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._d.get(key)
            if item is None:
                return None
            exp, val = item
            if exp < time.monotonic():
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return val

    def set(self, key: str, val: Any) -> None:
        with self._lock:
            self._d[key] = (time.monotonic() + self.ttl_s, val)
            self._d.move_to_end(key)
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()

    def __len__(self) -> int:
        return len(self._d)
