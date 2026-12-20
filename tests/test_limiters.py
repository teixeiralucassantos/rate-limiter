import pytest

from rate_limiter import (
    Decision,
    FixedWindow,
    LeakyBucket,
    ManualClock,
    SlidingWindowCounter,
    SlidingWindowLog,
    TokenBucket,
)


@pytest.fixture
def clock():
    return ManualClock()


class TestDecision:
    def test_is_truthy_when_allowed(self):
        assert Decision(allowed=True)

    def test_is_falsy_when_refused(self):
        assert not Decision(allowed=False)

    def test_headers_report_the_state(self):
        headers = Decision(allowed=True, remaining=7, limit=10, reset_after=3.2).headers()
        assert headers["RateLimit-Limit"] == "10"
        assert headers["RateLimit-Remaining"] == "7"
        assert headers["RateLimit-Reset"] == "3"

    def test_an_allowed_decision_has_no_retry_after(self):
        assert "Retry-After" not in Decision(allowed=True).headers()

    def test_retry_after_is_rounded_up(self):
        """Rounding 0.4s down to 0 invites an immediate retry certain to fail."""
        headers = Decision(allowed=False, retry_after=0.4).headers()
        assert headers["Retry-After"] == "1"

    def test_retry_after_rounds_up_a_fraction(self):
        headers = Decision(allowed=False, retry_after=2.1).headers()
        assert headers["Retry-After"] == "3"


class TestTokenBucket:
    def test_a_fresh_bucket_is_full(self, clock):
        assert TokenBucket(10, clock=clock).tokens == 10

    def test_allows_up_to_capacity_at_once(self, clock):
        bucket = TokenBucket(5, 10, clock=clock)
        assert all(bucket.allow() for _ in range(10))

    def test_refuses_past_capacity(self, clock):
        bucket = TokenBucket(5, 10, clock=clock)
        for _ in range(10):
            bucket.allow()
        assert not bucket.allow()

    def test_refills_at_the_rate(self, clock):
        bucket = TokenBucket(10, clock=clock)
        for _ in range(10):
            bucket.allow()
        clock.advance(0.5)
        assert bucket.tokens == pytest.approx(5)

    def test_refill_stops_at_capacity(self, clock):
        """An idle week must not bank a week's worth of requests."""
        bucket = TokenBucket(10, clock=clock)
        bucket.allow()
        clock.advance(604_800)
        assert bucket.tokens == 10

    def test_an_idle_client_banks_a_burst(self, clock):
        bucket = TokenBucket(2, 10, clock=clock)
        for _ in range(10):
            bucket.allow()
        clock.advance(5)
        assert sum(bucket.allow() for _ in range(10)) == 10

    def test_retry_after_says_when_one_token_arrives(self, clock):
        bucket = TokenBucket(2, 4, clock=clock)
        for _ in range(4):
            bucket.allow()
        assert bucket.acquire().retry_after == pytest.approx(0.5)

    def test_waiting_the_stated_time_works(self, clock):
        bucket = TokenBucket(2, 4, clock=clock)
        for _ in range(4):
            bucket.allow()
        clock.advance(bucket.acquire().retry_after)
        assert bucket.allow()

    def test_cost_consumes_proportionally(self, clock):
        bucket = TokenBucket(10, clock=clock)
        bucket.acquire(cost=4)
        assert bucket.tokens == pytest.approx(6)

    def test_a_cost_above_the_limit_is_refused_loudly(self, clock):
        """No amount of waiting makes it fit, so blocking would be a hang."""
        with pytest.raises(ValueError, match="can never be granted"):
            TokenBucket(10, clock=clock).acquire(cost=11)

    def test_a_non_positive_cost_is_refused(self, clock):
        with pytest.raises(ValueError, match="cost must be positive"):
            TokenBucket(10, clock=clock).acquire(cost=0)

    def test_peek_does_not_consume(self, clock):
        bucket = TokenBucket(10, clock=clock)
        bucket.peek()
        assert bucket.tokens == 10

    def test_peek_reports_a_refusal(self, clock):
        bucket = TokenBucket(1, clock=clock)
        bucket.allow()
        assert not bucket.peek().allowed

    def test_reset_refills(self, clock):
        bucket = TokenBucket(10, clock=clock)
        for _ in range(10):
            bucket.allow()
        bucket.reset()
        assert bucket.tokens == 10

    def test_capacity_defaults_to_the_rate(self, clock):
        assert TokenBucket(7, clock=clock).capacity == 7

    @pytest.mark.parametrize("rate,capacity", [(0, None), (-1, None), (1, 0), (1, -5)])
    def test_invalid_construction(self, rate, capacity, clock):
        with pytest.raises(ValueError):
            TokenBucket(rate, capacity, clock=clock)


class TestLeakyBucket:
    def test_a_fresh_bucket_is_empty(self, clock):
        assert LeakyBucket(10, clock=clock).level == 0

    def test_accepts_up_to_capacity(self, clock):
        bucket = LeakyBucket(5, 10, clock=clock)
        assert all(bucket.allow() for _ in range(10))

    def test_refuses_once_full(self, clock):
        bucket = LeakyBucket(5, 10, clock=clock)
        for _ in range(10):
            bucket.allow()
        assert not bucket.allow()

    def test_drains_at_the_rate(self, clock):
        bucket = LeakyBucket(10, clock=clock)
        for _ in range(10):
            bucket.allow()
        clock.advance(0.5)
        assert bucket.level == pytest.approx(5)

    def test_draining_stops_at_empty(self, clock):
        bucket = LeakyBucket(10, clock=clock)
        bucket.allow()
        clock.advance(3600)
        assert bucket.level == 0

    def test_an_idle_client_banks_nothing(self, clock):
        """This is the whole difference from a token bucket: idling earns no
        burst, so output stays smooth."""
        bucket = LeakyBucket(2, 2, clock=clock)
        clock.advance(100)
        assert sum(bucket.allow() for _ in range(10)) == 2

    def test_a_steady_rate_passes_indefinitely(self, clock):
        bucket = LeakyBucket(10, 10, clock=clock)
        allowed = 0
        for _ in range(100):
            if bucket.allow():
                allowed += 1
            clock.advance(0.1)
        assert allowed == 100

    def test_retry_after_says_when_room_appears(self, clock):
        bucket = LeakyBucket(2, 4, clock=clock)
        for _ in range(4):
            bucket.allow()
        assert bucket.acquire().retry_after == pytest.approx(0.5)

    def test_peek_does_not_fill(self, clock):
        bucket = LeakyBucket(10, clock=clock)
        bucket.peek()
        assert bucket.level == 0

    def test_reset_empties(self, clock):
        bucket = LeakyBucket(10, clock=clock)
        for _ in range(10):
            bucket.allow()
        bucket.reset()
        assert bucket.level == 0


class TestFixedWindow:
    def test_allows_up_to_the_limit(self, clock):
        window = FixedWindow(5, 60, clock=clock)
        assert all(window.allow() for _ in range(5))

    def test_refuses_past_the_limit(self, clock):
        window = FixedWindow(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
        assert not window.allow()

    def test_resets_on_the_boundary(self, clock):
        window = FixedWindow(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
        clock.advance(60)
        assert window.allow()

    def test_does_not_reset_early(self, clock):
        window = FixedWindow(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
        clock.advance(59.9)
        assert not window.allow()

    def test_the_boundary_burst_is_real(self, clock):
        """Documented, not hidden: twice the limit crosses a boundary. This is
        why the sliding variants exist."""
        window = FixedWindow(5, 60, clock=clock)
        clock.advance(59)
        passed = sum(window.allow() for _ in range(5))
        clock.advance(1)
        passed += sum(window.allow() for _ in range(5))
        assert passed == 10

    def test_a_long_idle_jumps_whole_windows(self, clock):
        """A limiter idle for a day must not loop once per window."""
        window = FixedWindow(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
        clock.advance(86_400)
        assert window.allow()

    def test_retry_after_is_the_time_to_the_boundary(self, clock):
        window = FixedWindow(1, 60, clock=clock)
        window.allow()
        clock.advance(10)
        assert window.acquire().retry_after == pytest.approx(50)

    @pytest.mark.parametrize("limit,size", [(0, 60), (-1, 60), (5, 0), (5, -1)])
    def test_invalid_construction(self, limit, size, clock):
        with pytest.raises(ValueError):
            FixedWindow(limit, size, clock=clock)


class TestSlidingWindowLog:
    def test_allows_up_to_the_limit(self, clock):
        window = SlidingWindowLog(5, 60, clock=clock)
        assert all(window.allow() for _ in range(5))

    def test_refuses_past_the_limit(self, clock):
        window = SlidingWindowLog(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
        assert not window.allow()

    def test_there_is_no_boundary_burst(self, clock):
        """The exact variant's reason to exist."""
        window = SlidingWindowLog(5, 60, clock=clock)
        clock.advance(59)
        passed = sum(window.allow() for _ in range(5))
        clock.advance(1)
        passed += sum(window.allow() for _ in range(5))
        assert passed == 5

    def test_allowance_returns_as_events_age_out(self, clock):
        window = SlidingWindowLog(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
            clock.advance(1)
        clock.advance(55)          # the first event is now 60s old
        assert window.allow()

    def test_only_the_aged_out_allowance_returns(self, clock):
        window = SlidingWindowLog(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
            clock.advance(1)
        clock.advance(55)
        window.allow()
        assert not window.allow()

    def test_old_events_are_evicted_from_memory(self, clock):
        window = SlidingWindowLog(100, 60, clock=clock)
        for _ in range(50):
            window.allow()
        clock.advance(61)
        assert window.used == 0

    def test_retry_after_points_at_the_oldest_event(self, clock):
        window = SlidingWindowLog(2, 60, clock=clock)
        window.allow()
        clock.advance(10)
        window.allow()
        assert window.acquire().retry_after == pytest.approx(50)

    def test_retry_after_accounts_for_a_large_cost(self, clock):
        """Freeing one slot is not enough when three are needed."""
        window = SlidingWindowLog(3, 60, clock=clock)
        for _ in range(3):
            window.allow()
            clock.advance(10)
        # All three must age out for a cost of 3 to fit, and the newest of
        # them was recorded at t=20, so the wait runs to t=80.
        decision = window.acquire(cost=3)
        assert decision.retry_after == pytest.approx(50)

    def test_waiting_the_stated_time_works(self, clock):
        window = SlidingWindowLog(3, 60, clock=clock)
        for _ in range(3):
            window.allow()
            clock.advance(10)
        clock.advance(window.acquire(cost=3).retry_after)
        assert window.allow(cost=3)

    def test_reset_clears_the_log(self, clock):
        window = SlidingWindowLog(5, 60, clock=clock)
        for _ in range(5):
            window.allow()
        window.reset()
        assert window.used == 0


class TestSlidingWindowCounter:
    def test_allows_up_to_the_limit(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        assert all(window.allow() for _ in range(10))

    def test_refuses_past_the_limit(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        assert not window.allow()

    def test_the_boundary_burst_is_damped(self, clock):
        """Not perfect like the log, but far better than a fixed window."""
        window = SlidingWindowCounter(10, 60, clock=clock)
        clock.advance(59)
        passed = sum(window.allow() for _ in range(10))
        clock.advance(1)
        passed += sum(window.allow() for _ in range(10))
        assert 10 <= passed < 20

    def test_the_estimate_decays_across_the_window(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        clock.advance(60)
        assert window.estimated_usage == pytest.approx(10)
        clock.advance(30)
        assert window.estimated_usage == pytest.approx(5)

    def test_two_idle_windows_discard_the_previous_count(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        clock.advance(120)
        assert window.estimated_usage == 0
        assert sum(window.allow() for _ in range(10)) == 10

    def test_a_long_idle_does_not_loop(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        clock.advance(86_400)
        assert window.allow()

    def test_retry_after_is_bounded_by_two_windows(self, clock):
        """One window is not the bound: a count made at the end of a window
        keeps weight into the next one, so the honest ceiling is two."""
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        assert 0 < window.acquire().retry_after <= 120

    def test_waiting_the_stated_time_works(self, clock):
        """Caught a real bug: retry_after pointed at the window boundary, but
        at the boundary the current count becomes the previous one at full
        weight, so the caller was refused at the exact instant it retried."""
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        clock.advance(window.acquire().retry_after)
        assert window.allow()

    def test_waiting_works_after_a_partial_window(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(6):
            window.allow()
        clock.advance(60)
        for _ in range(4):
            window.allow()
        decision = window.acquire()
        assert not decision.allowed
        clock.advance(decision.retry_after)
        assert window.allow()

    def test_waiting_works_for_a_large_cost(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        decision = window.acquire(cost=8)
        clock.advance(decision.retry_after)
        assert window.allow(cost=8)

    def test_the_boundary_alone_is_not_reported_as_enough(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        assert window.acquire().retry_after > 60

    def test_reset_clears_both_counters(self, clock):
        window = SlidingWindowCounter(10, 60, clock=clock)
        for _ in range(10):
            window.allow()
        clock.advance(60)
        window.reset()
        assert window.estimated_usage == 0


class TestAlgorithmComparison:
    """The same traffic through each algorithm, so the trade-offs are visible."""

    def burst_then_idle(self, limiter, clock):
        allowed = sum(limiter.allow() for _ in range(20))
        clock.advance(10)
        return allowed + sum(limiter.allow() for _ in range(20))

    def test_a_token_bucket_permits_the_configured_burst(self, clock):
        assert self.burst_then_idle(TokenBucket(1, 10, clock=clock), clock) == 20

    def test_a_leaky_bucket_permits_no_burst_beyond_capacity(self, clock):
        bucket = LeakyBucket(1, 1, clock=clock)
        assert self.burst_then_idle(bucket, clock) == 2

    def test_all_limiters_refuse_an_impossible_cost(self, clock):
        limiters = [
            TokenBucket(5, clock=clock),
            LeakyBucket(5, clock=clock),
            FixedWindow(5, 60, clock=clock),
            SlidingWindowLog(5, 60, clock=clock),
            SlidingWindowCounter(5, 60, clock=clock),
        ]
        for limiter in limiters:
            with pytest.raises(ValueError, match="can never be granted"):
                limiter.acquire(cost=6)

    def test_every_limiter_reports_its_limit(self, clock):
        assert TokenBucket(5, 9, clock=clock).limit == 9
        assert FixedWindow(7, 60, clock=clock).limit == 7
        assert SlidingWindowLog(7, 60, clock=clock).limit == 7
        assert SlidingWindowCounter(7, 60, clock=clock).limit == 7
