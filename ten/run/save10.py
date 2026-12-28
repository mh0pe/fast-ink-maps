"""Bound the maps waiting to be saved while a slow redraw is in progress."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from time import monotonic


class SaveQueue:
    """One producer, one stream per active writer, results in input order."""

    def __init__(self, write, streams, limit=4):
        if limit < 1:
            raise ValueError("the save limit must be positive")
        self._write = write
        self._streams = deque(streams)
        self.pool = ThreadPoolExecutor(max_workers=len(self._streams))
        self._limit = limit
        self._pending = {}  # output name -> (future, position)
        self.results = []
        self.wait_time = 0.0

    def _save(self, name, *args):
        # A slow writer may still own the stream used three submissions ago.
        # There are as many streams as workers. Deque pops and appends are atomic.
        stream = self._streams.popleft()
        try:
            return self._write(name, *args, stream)
        finally:
            self._streams.append(stream)

    def _collect(self, block):
        if block:
            start = monotonic()
            wait([f for f, _ in self._pending.values()], return_when=FIRST_COMPLETED)
            self.wait_time += monotonic() - start
        for name, (future, index) in list(self._pending.items()):
            if future.done():
                del self._pending[name]
                self.results[index] = future.result()

    def submit(self, name, *args):
        self._collect(False)
        # A repeated input writes the same files. Serialize those saves only.
        while len(self._pending) >= self._limit or name in self._pending:
            self._collect(True)
        self._pending[name] = self.pool.submit(self._save, name, *args), len(self.results)
        self.results.append(None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                while self._pending:
                    self._collect(True)
        finally:
            # No writer can outlive the run, even if another writer failed.
            self.pool.shutdown(wait=True, cancel_futures=True)
