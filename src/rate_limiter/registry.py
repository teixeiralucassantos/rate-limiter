"""Per-key limiting, tiers, and composing several limits at once."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .clock import Clock, SystemClock
from .limiters import Decision, Limiter, TokenBucket

#: How long an idle key's limiter is kept before it is dropped. Long enough
#: that a returning caller is still throttled; short enough that a million
#: one-off keys do not live forever.
DEFAULT_IDLE_SECONDS = 3600.0


class KeyedLimiter:
    """One limiter per key, created on demand and reaped when idle.

    Without reaping, a per-IP limiter is an unbounded dictionary keyed by
    anything the internet sends — which is a memory leak with a public
    trigger.
    """

    def __init__(
        self,
        factory: Callable[[], Limiter],
        *,
        clock: Clock | None = None,
        idle_seconds: float = DEFAULT_IDLE_SECONDS,
        max_keys: int | None = None,
    ) -> None:
        if idle_seconds <= 0:
            raise ValueError("idle_seconds must be positive")
        if max_keys is not None and max_keys < 1:
            raise ValueError("max_keys must be at least 1")
        self._factory = factory
        self._clock = clock or SystemClock()
        self.idle_seconds = float(idle_seconds)
        self.max_keys = max_keys
        self._limiters: dict[str, Limiter] = {}
        self._touched: dict[str, float] = {}
        self._lock = threading.Lock()

    def _limiter_for(self, key: str) -> Limiter:
        now = self._clock.monotonic()
        limiter = self._limiters.get(key)
        if limiter is None:
            self._reap(now)
            if self.max_keys is not None and len(self._limiters) >= self.max_keys:
                # Drop the least recently seen key rather than refusing to
                # track a new one: an untracked caller is an unlimited one.
                oldest = min(self._touched, key=self._touched.__getitem__)
                del self._limiters[oldest]
                del self._touched[oldest]
            limiter = self._factory()
            self._limiters[key] = limiter
        self._touched[key] = now
        return limiter

    def _reap(self, now: float) -> int:
        cutoff = now - self.idle_seconds
        stale = [key for key, seen in self._touched.items() if seen <= cutoff]
        for key in stale:
            del self._limiters[key]
            del self._touched[key]
        return len(stale)

    def acquire(self, key: str, cost: float = 1.0) -> Decision:
        with self._lock:
            limiter = self._limiter_for(key)
        return limiter.acquire(cost)

    def peek(self, key: str, cost: float = 1.0) -> Decision:
        with self._lock:
            limiter = self._limiter_for(key)
        return limiter.peek(cost)

    def allow(self, key: str, cost: float = 1.0) -> bool:
        return self.acquire(key, cost).allowed

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._limiters.clear()
                self._touched.clear()
            else:
                self._limiters.pop(key, None)
                self._touched.pop(key, None)

    def reap(self) -> int:
        """Drop idle keys now; returns how many went."""
        with self._lock:
            return self._reap(self._clock.monotonic())

    def __len__(self) -> int:
        with self._lock:
            return len(self._limiters)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._limiters

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._limiters)


@dataclass(frozen=True)
class Tier:
    """A named allowance, so limits live in configuration rather than code."""

    name: str
    rate: float
    capacity: float | None = None

    def build(self, *, clock: Clock | None = None) -> Limiter:
        return TokenBucket(self.rate, self.capacity, clock=clock)


class TieredLimiter:
    """Per-key limiting where the allowance depends on the caller's tier.

    A key that changes tier gets a fresh limiter, which is the honest
    behaviour: carrying a free plan's exhausted bucket into a paid plan would
    make an upgrade do nothing until the bucket refilled.
    """

    def __init__(
        self,
        tiers: Mapping[str, Tier] | Iterable[Tier],
        *,
        default_tier: str,
        clock: Clock | None = None,
        idle_seconds: float = DEFAULT_IDLE_SECONDS,
    ) -> None:
        if not isinstance(tiers, Mapping):
            tiers = {tier.name: tier for tier in tiers}
        if default_tier not in tiers:
            raise ValueError(f"default tier {default_tier!r} is not among the tiers")
        self.tiers = dict(tiers)
        self.default_tier = default_tier
        self._clock = clock or SystemClock()
        self._registries = {
            name: KeyedLimiter(
                lambda tier=tier: tier.build(clock=self._clock),
                clock=self._clock,
                idle_seconds=idle_seconds,
            )
            for name, tier in self.tiers.items()
        }
        self._assigned: dict[str, str] = {}
        self._lock = threading.Lock()

    def assign(self, key: str, tier: str) -> None:
        if tier not in self.tiers:
            raise ValueError(f"unknown tier: {tier}")
        with self._lock:
            previous = self._assigned.get(key)
            if previous is not None and previous != tier:
                self._registries[previous].reset(key)
            self._assigned[key] = tier

    def tier_of(self, key: str) -> str:
        with self._lock:
            return self._assigned.get(key, self.default_tier)

    def acquire(self, key: str, cost: float = 1.0) -> Decision:
        return self._registries[self.tier_of(key)].acquire(key, cost)

    def peek(self, key: str, cost: float = 1.0) -> Decision:
        return self._registries[self.tier_of(key)].peek(key, cost)

    def allow(self, key: str, cost: float = 1.0) -> bool:
        return self.acquire(key, cost).allowed

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            keys = [key] if key is not None else None
        for registry in self._registries.values():
            registry.reset(key)
        if key is not None:
            with self._lock:
                self._assigned.pop(key, None)


class CompositeLimiter:
    """Several limits that must all pass, such as 10/second and 1000/hour.

    Checking in order and consuming as it goes would charge the first limit
    for a request the second refuses, so the limits are **peeked first** and
    only consumed once every one of them agrees.
    """

    def __init__(self, limiters: Sequence[Limiter], *, names: Sequence[str] | None = None) -> None:
        if not limiters:
            raise ValueError("a composite needs at least one limiter")
        if names is not None and len(names) != len(limiters):
            raise ValueError("names must match the number of limiters")
        self.limiters = list(limiters)
        self.names = list(names) if names else [f"limit{i}" for i in range(len(limiters))]
        self._lock = threading.Lock()

    @property
    def limit(self) -> float:
        return min(limiter.limit for limiter in self.limiters)

    def acquire(self, cost: float = 1.0) -> Decision:
        with self._lock:
            decisions = [limiter.peek(cost) for limiter in self.limiters]
            refusals = [d for d in decisions if not d.allowed]
            if refusals:
                # Report the longest wait: satisfying the shortest one still
                # leaves the request refused.
                worst = max(refusals, key=lambda d: d.retry_after)
                return worst
            # Report what the consumption actually left, not what the peek
            # saw: the peek was taken before any limit was charged.
            granted = [limiter.acquire(cost) for limiter in self.limiters]
            return min(granted, key=lambda d: d.remaining)

    def peek(self, cost: float = 1.0) -> Decision:
        decisions = [limiter.peek(cost) for limiter in self.limiters]
        refusals = [d for d in decisions if not d.allowed]
        if refusals:
            return max(refusals, key=lambda d: d.retry_after)
        return min(decisions, key=lambda d: d.remaining)

    def allow(self, cost: float = 1.0) -> bool:
        return self.acquire(cost).allowed

    def reset(self) -> None:
        for limiter in self.limiters:
            limiter.reset()

    def blocking_limit(self, cost: float = 1.0) -> str | None:
        """Which named limit would refuse this request, if any."""
        for name, limiter in zip(self.names, self.limiters):
            if not limiter.peek(cost).allowed:
                return name
        return None
