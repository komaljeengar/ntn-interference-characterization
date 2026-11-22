"""Wall-clock timing helper."""

from __future__ import annotations

import time
from types import TracebackType


class Timer:
    """Context manager measuring elapsed wall-clock time in seconds.

    Examples
    --------
    >>> with Timer() as t:
    ...     pass
    >>> t.elapsed >= 0
    True
    """

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.elapsed = time.perf_counter() - self._t0
