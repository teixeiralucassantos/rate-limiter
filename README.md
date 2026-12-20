# rate-limiter

Five rate-limiting algorithms with a common interface, per-key tracking with
reaping, plans, and composed limits — all telling the caller *when* to retry.

## Problem

The usual rate limiter is a dictionary of counters, and it fails in ways that
only show up in production:

- The dictionary is keyed by IP and never pruned, so it is a memory leak with
  a public trigger.
- It answers "no" without saying for how long, so every refused client retries
  immediately and makes the overload worse.
- It uses a fixed window, so twice the limit crosses every boundary.
- It uses `time.time()`, so an NTP correction either lets a caller spend the
  same window twice or locks them out until the clock catches up.
- Two limits ("10/second and 1000/hour") are checked in order, so the first one
  is charged for requests the second refuses.
- A customer upgrades their plan and stays throttled, because their exhausted
  bucket came with them.

## The algorithms

| Algorithm | Burst | Memory | Use it when |
| --------- | ----- | ------ | ----------- |
| `TokenBucket` | up to capacity | O(1) | Callers are bursty but the long-run average is what matters. The usual default. |
| `LeakyBucket` | none | O(1) | The thing downstream cannot absorb a burst at all. |
| `FixedWindow` | 2× at a boundary | O(1) | You must match an upstream API that enforces exactly this. |
| `SlidingWindowLog` | none, exact | O(limit) | Correctness at the boundary matters and the limit is small. |
| `SlidingWindowCounter` | slightly damped | O(1) | The practical middle ground. |

The same burst of 5 either side of a window boundary, with a limit of 5:

```
FixedWindow            10/10 passed   <- the boundary burst
SlidingWindowCounter    5/10 passed
SlidingWindowLog        5/10 passed
```

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.10+. No runtime dependencies.

## Usage

```python
from rate_limiter import TokenBucket

limiter = TokenBucket(rate=10, capacity=20)      # 10/s, bursting to 20

decision = limiter.acquire()
if not decision:
    return 429, decision.headers()
```

Every decision says what happened and what to do:

```python
decision.allowed       # False
decision.remaining     # 0.0
decision.retry_after   # 0.5  — seconds until it would succeed
decision.limit         # 20.0
decision.headers()
# {'RateLimit-Limit': '20', 'RateLimit-Remaining': '0',
#  'RateLimit-Reset': '2', 'Retry-After': '1'}
```

`acquire()` consumes; `peek()` asks without consuming; `allow()` is
`acquire().allowed` for when the answer is all you need. A `cost` greater than
1 charges proportionally — useful when requests are not equal.

### Per key

```python
from rate_limiter import KeyedLimiter, TokenBucket

per_ip = KeyedLimiter(
    lambda: TokenBucket(10, 20),
    idle_seconds=3600,       # forget a key after an hour of silence
    max_keys=100_000,        # and never hold more than this many
)

if not per_ip.allow(request.remote_addr):
    return 429
```

Limiters are created on demand, idle keys are reaped when a new one arrives
(or on an explicit `reap()`), and `max_keys` evicts the least recently seen —
dropping the stalest key rather than refusing to track a new one, because an
untracked caller is an unlimited one.

### Plans

```python
from rate_limiter import Tier, TieredLimiter

limiter = TieredLimiter(
    [Tier("free", rate=2, capacity=2),
     Tier("pro", rate=10, capacity=10),
     Tier("enterprise", rate=100, capacity=100)],
    default_tier="free",
)

limiter.assign(customer_id, "pro")     # the new allowance applies at once
limiter.allow(customer_id)
```

### Several limits at once

```python
from rate_limiter import CompositeLimiter, SlidingWindowLog, TokenBucket

limiter = CompositeLimiter(
    [TokenBucket(10, 10), SlidingWindowLog(1000, 3600)],
    names=["per-second", "per-hour"],
)

decision = limiter.acquire()
limiter.blocking_limit()     # 'per-hour' — which one said no
```

Limits are **peeked first and consumed only once all of them agree**, so a
refused request is charged to nothing. A refusal reports the *longest* wait,
since satisfying the shortest one still leaves the request refused.

### Testing

Every limiter takes a clock, so a test moves time by hand instead of sleeping:

```python
from rate_limiter import ManualClock, TokenBucket

clock = ManualClock()
bucket = TokenBucket(2, 4, clock=clock)

for _ in range(4):
    bucket.allow()

decision = bucket.acquire()
clock.advance(decision.retry_after)
assert bucket.allow()            # the stated wait is actually enough
```

## Decisions worth knowing

**`time.monotonic`, never `time.time`.** A wall clock that steps backwards
over an NTP correction would let a caller spend the same window twice, or lock
them out until the clock catches up. `ManualClock` refuses to go backwards for
the same reason.

**A cost above the limit raises instead of blocking.** No amount of waiting
makes a request larger than the limit fit, so waiting would be a hang.

**`Retry-After` is rounded up.** Rounding 0.4 seconds down to 0 invites an
immediate retry that is certain to fail.

**Waiting the stated `retry_after` actually works.** Every algorithm has a test
that advances the clock by exactly `retry_after` and asserts the next request
passes. This is where two real bugs were found (see Tests).

**A long idle period jumps whole windows.** A limiter untouched for a day
computes the current window directly rather than looping once per window.

**Changing tier resets the key's limiter, but re-asserting the same tier does
not.** An upgrade grants the new allowance immediately; a client re-sending
its own tier cannot use that to refill.

**Two idle windows discard the previous count** in the sliding counter: a
window that old tells you nothing about current traffic.

**The fixed window's boundary burst is tested, not hidden.** It is the reason
the sliding variants exist, and the test asserts the doubling explicitly.

## Architecture

| Module        | Responsibility                                                 |
| ------------- | -------------------------------------------------------------- |
| `clock.py`    | `SystemClock`, `ManualClock` — time as a dependency.                |
| `limiters.py` | `Decision` and the five algorithms behind one `Limiter` base.        |
| `registry.py` | Per-key tracking, reaping, tiers, composition.                       |

```
src/rate_limiter/
    __init__.py   clock.py   limiters.py   registry.py
tests/
    test_limiters.py   test_registry.py
```

## Tests

```bash
pytest
```

119 tests, none of which sleep. Two found real bugs:

- **`SlidingWindowCounter.retry_after` pointed at the window boundary.** At
  that boundary the current count becomes the previous one at full weight, so
  the estimate is unchanged and the caller was refused at the exact instant it
  was told to retry. The wait now accounts for the decay that happens *after*
  the roll, which means its honest ceiling is two windows, not one.
- **`CompositeLimiter.acquire` reported a stale `remaining`.** It returned the
  value from the peek taken before any limit was charged, so it was always one
  too high.

The suite also covers concurrency: eight threads hammering one shared key get
exactly the limit between them, never more.

## Known limitations

- **In-process only.** Nothing is shared between workers, so N processes
  enforce N times the limit. A distributed limiter needs Redis and atomic
  scripts, which would mean a dependency.
- **No blocking `wait()`.** `acquire` returns a decision; sleeping on
  `retry_after` is the caller's choice, not something a library should do to a
  request thread.
- **`SlidingWindowLog` is O(limit) in memory per key.** Fine for a few hundred
  per user; not for a million-per-minute global limit.
- **`SlidingWindowCounter` estimates.** It assumes the previous window's
  traffic was evenly spread, so it can be slightly off either way. That is the
  trade for constant memory.
- **Non-transactional across limiters is impossible to avoid entirely.** The
  composite holds its own lock, but a limiter shared between a composite and
  something else can interleave.
- **Reaping happens on access, not on a timer.** A limiter that stops being
  called keeps its keys until something calls `reap()`.

## License

MIT — see [LICENSE](LICENSE).
