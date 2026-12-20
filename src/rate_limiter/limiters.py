"""The limiting algorithms themselves."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

from .clock import Clock, SystemClock


@dataclass(frozen=True)
class Decision:
    """The answer to one request, and why.

    ``retry_after`` is the point of the whole exercise: a caller told only
    "no" will retry immediately and make the overload worse.
    """

    allowed: bool
    remaining: float = 0.0
    retry_after: float = 0.0
    limit: float = 0.0
    reset_after: float = 0.0

    def __bool__(self) -> bool:
        return self.allowed

    def headers(self) -> dict[str, str]:
        """The response headers that tell a client what happened."""
        headers = {
            "RateLimit-Limit": str(int(self.limit)),
            "RateLimit-Remaining": str(int(self.remaining)),
            "RateLimit-Reset": str(max(0, round(self.reset_after))),
        }
        if not self.allowed:
            # Rounded up: rounding 0.4s down to 0 invites an immediate retry
            # that is certain to fail.
            headers["Retry-After"] = str(max(1, -(-self.retry_after // 1)).__int__())
        return headers


class Limiter(ABC):
    """A rate limiter for one caller.

    ``acquire`` both asks and consumes. ``peek`` asks without consuming, for a
    health check or a preflight.
    """

    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._lock = threading.Lock()

    @property
    @abstractmethod
    def limit(self) -> float:
        """How many units the caller gets per window."""

    @abstractmethod
    def _try(self, cost: float, consume: bool) -> Decision: ...

    def acquire(self, cost: float = 1.0) -> Decision:
        if cost <= 0:
            raise ValueError("cost must be positive")
        if cost > self.limit:
            # Refuse rather than block forever: no amount of waiting makes a
            # request larger than the limit fit.
            raise ValueError(
                f"cost {cost} exceeds the limit {self.limit}; it can never be granted"
            )
        with self._lock:
            return self._try(cost, consume=True)

    def peek(self, cost: float = 1.0) -> Decision:
        with self._lock:
            return self._try(cost, consume=False)

    def allow(self, cost: float = 1.0) -> bool:
        return self.acquire(cost).allowed

    def reset(self) -> None:
        with self._lock:
            self._reset()

    @abstractmethod
    def _reset(self) -> None: ...


class TokenBucket(Limiter):
    """Capacity refilled at a steady rate; a burst is allowed up to capacity.

    The default when callers are bursty but their long-run average matters:
    an idle client banks allowance and can spend it at once.
    """

    def __init__(
        self,
        rate: float,
        capacity: float | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        capacity = rate if capacity is None else capacity
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        super().__init__(clock=clock)
        self.rate = float(rate)
        self.capacity = float(capacity)
        self._tokens = float(capacity)
        self._updated = self._clock.monotonic()

    @property
    def limit(self) -> float:
        return self.capacity

    def _refill(self) -> None:
        now = self._clock.monotonic()
        elapsed = now - self._updated
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._updated = now

    def _try(self, cost: float, consume: bool) -> Decision:
        self._refill()
        reset_after = (self.capacity - self._tokens) / self.rate

        if self._tokens >= cost:
            if consume:
                self._tokens -= cost
            return Decision(
                allowed=True,
                remaining=self._tokens,
                limit=self.capacity,
                reset_after=reset_after,
            )

        return Decision(
            allowed=False,
            remaining=self._tokens,
            retry_after=(cost - self._tokens) / self.rate,
            limit=self.capacity,
            reset_after=reset_after,
        )

    def _reset(self) -> None:
        self._tokens = self.capacity
        self._updated = self._clock.monotonic()

    @property
    def tokens(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens


class LeakyBucket(Limiter):
    """A queue that drains at a fixed rate; output is perfectly smooth.

    Use this to protect something that cannot absorb a burst at all — a
    downstream API with a hard per-second ceiling. A token bucket would let
    ten requests through at once; this one never does.
    """

    def __init__(
        self,
        rate: float,
        capacity: float | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        capacity = rate if capacity is None else capacity
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        super().__init__(clock=clock)
        self.rate = float(rate)
        self.capacity = float(capacity)
        self._level = 0.0
        self._updated = self._clock.monotonic()

    @property
    def limit(self) -> float:
        return self.capacity

    def _leak(self) -> None:
        now = self._clock.monotonic()
        elapsed = now - self._updated
        if elapsed > 0:
            self._level = max(0.0, self._level - elapsed * self.rate)
            self._updated = now

    def _try(self, cost: float, consume: bool) -> Decision:
        self._leak()
        free = self.capacity - self._level

        if free >= cost:
            if consume:
                self._level += cost
            return Decision(
                allowed=True,
                remaining=self.capacity - self._level,
                limit=self.capacity,
                reset_after=self._level / self.rate,
            )

        return Decision(
            allowed=False,
            remaining=free,
            retry_after=(cost - free) / self.rate,
            limit=self.capacity,
            reset_after=self._level / self.rate,
        )

    def _reset(self) -> None:
        self._level = 0.0
        self._updated = self._clock.monotonic()

    @property
    def level(self) -> float:
        with self._lock:
            self._leak()
            return self._level


class FixedWindow(Limiter):
    """A counter reset on a wall-clock boundary.

    The cheapest to implement and the easiest to abuse: a caller can spend the
    whole allowance at the end of one window and again at the start of the
    next, so twice the limit passes across the boundary. Provided because it
    is what many APIs actually enforce, and matching their accounting matters
    more than being theoretically better.
    """

    def __init__(
        self, limit: float, window: float, *, clock: Clock | None = None
    ) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window <= 0:
            raise ValueError("window must be positive")
        super().__init__(clock=clock)
        self._limit = float(limit)
        self.window = float(window)
        self._count = 0.0
        self._window_start = self._clock.monotonic()

    @property
    def limit(self) -> float:
        return self._limit

    def _roll(self) -> None:
        now = self._clock.monotonic()
        elapsed = now - self._window_start
        if elapsed >= self.window:
            # Jump whole windows rather than looping: a limiter idle for a day
            # must not iterate once per window to catch up.
            self._window_start += (elapsed // self.window) * self.window
            self._count = 0.0

    def _try(self, cost: float, consume: bool) -> Decision:
        self._roll()
        reset_after = self.window - (self._clock.monotonic() - self._window_start)

        if self._count + cost <= self._limit:
            if consume:
                self._count += cost
            return Decision(
                allowed=True,
                remaining=self._limit - self._count,
                limit=self._limit,
                reset_after=reset_after,
            )

        return Decision(
            allowed=False,
            remaining=self._limit - self._count,
            retry_after=reset_after,
            limit=self._limit,
            reset_after=reset_after,
        )

    def _reset(self) -> None:
        self._count = 0.0
        self._window_start = self._clock.monotonic()


class SlidingWindowLog(Limiter):
    """Exact: every timestamp is kept and old ones are dropped.

    Correct at any boundary, at the cost of memory proportional to the limit.
    Fine for a per-user limit of a few hundred; not for a million-per-minute
    global one.
    """

    def __init__(
        self, limit: float, window: float, *, clock: Clock | None = None
    ) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window <= 0:
            raise ValueError("window must be positive")
        super().__init__(clock=clock)
        self._limit = float(limit)
        self.window = float(window)
        self._events: deque[tuple[float, float]] = deque()

    @property
    def limit(self) -> float:
        return self._limit

    def _evict(self) -> float:
        cutoff = self._clock.monotonic() - self.window
        while self._events and self._events[0][0] <= cutoff:
            self._events.popleft()
        return sum(cost for _, cost in self._events)

    def _try(self, cost: float, consume: bool) -> Decision:
        used = self._evict()
        now = self._clock.monotonic()
        reset_after = (
            (self._events[0][0] + self.window - now) if self._events else 0.0
        )

        if used + cost <= self._limit:
            if consume:
                self._events.append((now, cost))
            return Decision(
                allowed=True,
                remaining=self._limit - used - (cost if consume else 0),
                limit=self._limit,
                reset_after=reset_after,
            )

        # Wait until enough of the oldest events age out to make room.
        needed = used + cost - self._limit
        freed = 0.0
        retry_after = reset_after
        for timestamp, event_cost in self._events:
            freed += event_cost
            retry_after = timestamp + self.window - now
            if freed >= needed:
                break

        return Decision(
            allowed=False,
            remaining=self._limit - used,
            retry_after=max(0.0, retry_after),
            limit=self._limit,
            reset_after=reset_after,
        )

    def _reset(self) -> None:
        self._events.clear()

    @property
    def used(self) -> float:
        with self._lock:
            return self._evict()


class SlidingWindowCounter(Limiter):
    """Two counters and a weighted estimate: the practical middle ground.

    Keeps the previous window's count and weights it by how much of the
    current window has elapsed, which removes the fixed-window boundary burst
    using constant memory. The estimate assumes the previous window's requests
    were spread evenly, so it can be slightly off either way — the trade for
    not storing every timestamp.
    """

    def __init__(
        self, limit: float, window: float, *, clock: Clock | None = None
    ) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window <= 0:
            raise ValueError("window must be positive")
        super().__init__(clock=clock)
        self._limit = float(limit)
        self.window = float(window)
        self._current = 0.0
        self._previous = 0.0
        self._window_start = self._clock.monotonic()

    @property
    def limit(self) -> float:
        return self._limit

    def _roll(self) -> None:
        now = self._clock.monotonic()
        elapsed = now - self._window_start
        if elapsed < self.window:
            return
        windows = int(elapsed // self.window)
        # Two or more windows of silence means the previous one is irrelevant.
        self._previous = self._current if windows == 1 else 0.0
        self._current = 0.0
        self._window_start += windows * self.window

    def _estimate(self) -> float:
        self._roll()
        elapsed = self._clock.monotonic() - self._window_start
        weight = 1.0 - (elapsed / self.window)
        return self._previous * weight + self._current

    def _try(self, cost: float, consume: bool) -> Decision:
        used = self._estimate()
        elapsed = self._clock.monotonic() - self._window_start
        reset_after = self.window - elapsed

        if used + cost <= self._limit:
            if consume:
                self._current += cost
            return Decision(
                allowed=True,
                remaining=max(0.0, self._limit - used - (cost if consume else 0)),
                limit=self._limit,
                reset_after=reset_after,
            )

        retry_after = self._wait_for(cost, reset_after)

        return Decision(
            allowed=False,
            remaining=max(0.0, self._limit - used),
            retry_after=max(0.0, retry_after),
            limit=self._limit,
            reset_after=reset_after,
        )

    def _wait_for(self, cost: float, reset_after: float) -> float:
        """How long until the weighted estimate leaves room for ``cost``.

        Waiting only to the window boundary is not enough, and assuming it is
        was a real bug: at the boundary the current count becomes the previous
        one with full weight, so the estimate is unchanged and the caller is
        refused again at the exact moment it was told to retry.
        """
        headroom = self._limit - cost

        # Within the current window, only the previous window's share decays.
        if self._previous > 0:
            # previous * (1 - elapsed/window) + current <= limit - cost
            allowed_previous = headroom - self._current
            if allowed_previous >= self._previous:
                return 0.0
            if allowed_previous > 0:
                elapsed_needed = self.window * (1 - allowed_previous / self._previous)
                elapsed_now = self.window - reset_after
                if elapsed_needed > elapsed_now:
                    return elapsed_needed - elapsed_now

        # Otherwise wait past the boundary, after which the current count
        # becomes the previous one and starts decaying in its turn.
        after_roll = self._current
        if after_roll <= headroom:
            return reset_after
        if headroom <= 0:
            # Even an empty window cannot fit it; the caller is told to wait a
            # whole window rather than being given a misleading zero.
            return reset_after + self.window
        return reset_after + self.window * (1 - headroom / after_roll)

    def _reset(self) -> None:
        self._current = 0.0
        self._previous = 0.0
        self._window_start = self._clock.monotonic()

    @property
    def estimated_usage(self) -> float:
        with self._lock:
            return self._estimate()
