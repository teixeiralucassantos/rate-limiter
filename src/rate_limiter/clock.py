"""Time, injected rather than imported.

A rate limiter tested against the real clock either sleeps for real, making
the suite slow, or asserts on timings that are flaky on a loaded machine.
Every algorithm here takes a clock, so the tests move time by hand.
"""

from __future__ import annotations

import threading
import time
from typing import Protocol


class Clock(Protocol):
    def monotonic(self) -> float: ...


class SystemClock:
    """The real clock.

    Uses :func:`time.monotonic`, not :func:`time.time`: a wall clock that steps
    backwards over an NTP correction would let a caller spend the same window
    twice, or lock them out until the clock catches up.
    """

    __slots__ = ()

    def monotonic(self) -> float:
        return time.monotonic()


class ManualClock:
    """A clock that only moves when told to."""

    __slots__ = ("_now", "_lock")

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("a monotonic clock cannot go backwards")
        with self._lock:
            self._now += seconds
            return self._now

    def set(self, when: float) -> None:
        with self._lock:
            if when < self._now:
                raise ValueError("a monotonic clock cannot go backwards")
            self._now = float(when)
