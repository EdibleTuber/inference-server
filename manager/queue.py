"""
FIFO request queue for the model manager.

All incoming inference requests go through this queue, processed one at a
time. This ensures serial access to llama-server (single GPU, one request
at a time maximizes throughput per request).

During model swaps, requests accumulate and are processed once the swap
completes. If the queue hits its max depth, new requests are rejected
with QueueFullError (the API layer translates this to 503).
"""
import asyncio
import time
from collections import deque
from typing import Any


class RequestQueue:
    """Async FIFO queue with a configurable size limit."""

    class QueueFullError(Exception):
        """Raised when the queue is at capacity."""
        pass

    def __init__(self, max_size: int = 20):
        self._max_size = max_size
        self._queue: asyncio.Queue = asyncio.Queue()
        self._depth = 0
        # Enqueue time of every queued item, in step with _queue: the head's
        # age (oldest_wait_seconds) comes from its front.
        self._stamps: deque[float] = deque()

    @property
    def depth(self) -> int:
        """Number of requests currently waiting."""
        return self._depth

    @property
    def max_size(self) -> int:
        """Maximum queue capacity."""
        return self._max_size

    def empty(self) -> bool:
        """True if no requests are waiting."""
        return self._depth == 0

    def oldest_wait_seconds(self, now: float) -> float | None:
        """How long the item at the head of the queue has been waiting, or
        None if the queue is empty. `now` is a `time.monotonic()` reading."""
        if not self._stamps:
            return None
        return now - self._stamps[0]

    def items(self) -> list:
        """A snapshot of the queued items, in FIFO order, removing nothing.

        asyncio.Queue offers no way to look at what it holds, and deciding a
        swap (auto-swap design D3) means reading the queue without consuming
        it, so this reads the deque behind it. A view only: nothing here
        changes depth or the stamps, and drain() still removes everything.
        """
        return list(self._queue._queue)

    async def enqueue(self, item: Any) -> None:
        """Add a request to the back of the queue.

        Raises QueueFullError if at capacity.
        """
        if self._depth >= self._max_size:
            raise self.QueueFullError(
                f"Queue is full ({self._depth}/{self._max_size})"
            )
        await self._queue.put(item)
        self._depth += 1
        # Stamp only on success: an item refused above leaves no stamp.
        self._stamps.append(time.monotonic())

    def enqueue_all(self, items: list) -> None:
        """Add every item, in the given order, or none of them.

        Not async, deliberately: nothing may run between reading the queue's
        plan and putting a swap and its request in (auto-swap design D4), so
        this must not suspend -- put_nowait is enqueue's append without the
        await. Room for the whole batch is checked first: a queue that cannot
        take both refuses both, and leaves no stamp and no swap stranded with
        no request behind it.
        """
        if self._depth + len(items) > self._max_size:
            raise self.QueueFullError(
                f"Queue is full ({self._depth}/{self._max_size})"
            )
        for item in items:
            self._queue.put_nowait(item)
            self._depth += 1
            self._stamps.append(time.monotonic())

    async def dequeue(self) -> Any:
        """Remove and return the next request. Blocks until available."""
        item = await self._queue.get()
        self._depth -= 1
        self._stamps.popleft()
        return item

    def drain(self) -> list:
        """Remove and return all items. Used on error to send 503s."""
        items = []
        while not self._queue.empty():
            items.append(self._queue.get_nowait())
            self._depth -= 1
        # Clear every stamp in step with the items so nothing stale survives.
        self._stamps.clear()
        return items
