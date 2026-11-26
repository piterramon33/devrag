"""Database connection pool for Checkout API."""

import os
import queue
from contextlib import contextmanager

DB_POOL_SIZE = int(os.environ.get("DB_POOL_SIZE", "20"))
DB_POOL_TIMEOUT_SECONDS = float(os.environ.get("DB_POOL_TIMEOUT_SECONDS", "3"))


class PoolTimeoutError(RuntimeError):
    """Raised when no database connection becomes free within the timeout."""


class ConnectionPool:
    """A fixed-size pool. Requests wait for a free connection, then fail fast."""

    def __init__(self, connect, size: int = DB_POOL_SIZE) -> None:
        self._free: queue.Queue = queue.Queue(maxsize=size)
        for _ in range(size):
            self._free.put(connect())

    def acquire(self, timeout: float = DB_POOL_TIMEOUT_SECONDS):
        try:
            return self._free.get(timeout=timeout)
        except queue.Empty:
            raise PoolTimeoutError("timed out waiting for a database connection") from None

    def release(self, connection) -> None:
        self._free.put(connection)

    @contextmanager
    def connection(self):
        """Borrow a connection for the duration of a ``with`` block.

        Keep the block short. Never call PayGate or any other network service
        while holding a connection: a slow dependency then exhausts the pool.
        """
        connection = self.acquire()
        try:
            yield connection
        finally:
            self.release(connection)
