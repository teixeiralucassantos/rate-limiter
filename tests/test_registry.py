import threading

import pytest

from rate_limiter import (
    CompositeLimiter,
    FixedWindow,
    KeyedLimiter,
    LeakyBucket,
    ManualClock,
    SlidingWindowLog,
    Tier,
    TieredLimiter,
    TokenBucket,
)


@pytest.fixture
def clock():
    return ManualClock()


class TestKeyedLimiter:
    @pytest.fixture
    def keyed(self, clock):
        return KeyedLimiter(lambda: TokenBucket(5, 5, clock=clock), clock=clock)

    def test_each_key_gets_its_own_allowance(self, keyed):
        assert all(keyed.allow("ana") for _ in range(5))
        assert keyed.allow("bruno")

    def test_one_key_exhausting_does_not_affect_another(self, keyed):
        for _ in range(5):
            keyed.allow("ana")
        assert not keyed.allow("ana")
        assert all(keyed.allow("bruno") for _ in range(5))

    def test_limiters_are_created_on_demand(self, keyed):
        assert len(keyed) == 0
        keyed.allow("ana")
        assert len(keyed) == 1

    def test_the_same_key_reuses_its_limiter(self, keyed):
        keyed.allow("ana")
        keyed.allow("ana")
        assert len(keyed) == 1

    def test_idle_keys_are_reaped(self, clock):
        """A per-IP limiter without reaping is a memory leak with a public
        trigger."""
        keyed = KeyedLimiter(
            lambda: TokenBucket(5, clock=clock), clock=clock, idle_seconds=60
        )
        keyed.allow("ana")
        clock.advance(61)
        assert keyed.reap() == 1
        assert len(keyed) == 0

    def test_an_active_key_is_not_reaped(self, clock):
        keyed = KeyedLimiter(
            lambda: TokenBucket(5, clock=clock), clock=clock, idle_seconds=60
        )
        keyed.allow("ana")
        clock.advance(30)
        keyed.allow("ana")
        clock.advance(40)
        assert keyed.reap() == 0

    def test_reaping_happens_when_a_new_key_arrives(self, clock):
        keyed = KeyedLimiter(
            lambda: TokenBucket(5, clock=clock), clock=clock, idle_seconds=60
        )
        keyed.allow("ana")
        clock.advance(61)
        keyed.allow("bruno")
        assert keyed.keys() == ["bruno"]

    def test_a_reaped_key_starts_fresh(self, clock):
        keyed = KeyedLimiter(
            lambda: TokenBucket(5, 5, clock=clock), clock=clock, idle_seconds=60
        )
        for _ in range(5):
            keyed.allow("ana")
        clock.advance(61)
        keyed.reap()
        assert keyed.allow("ana")

    def test_max_keys_evicts_the_least_recently_seen(self, clock):
        """An untracked caller is an unlimited one, so a new key is admitted by
        dropping the stalest rather than being refused."""
        keyed = KeyedLimiter(
            lambda: TokenBucket(5, clock=clock), clock=clock, max_keys=2
        )
        keyed.allow("a")
        clock.advance(1)
        keyed.allow("b")
        clock.advance(1)
        keyed.allow("a")
        clock.advance(1)
        keyed.allow("c")
        assert sorted(keyed.keys()) == ["a", "c"]

    def test_max_keys_is_respected(self, clock):
        keyed = KeyedLimiter(
            lambda: TokenBucket(5, clock=clock), clock=clock, max_keys=3
        )
        for index in range(10):
            keyed.allow(f"key{index}")
            clock.advance(1)
        assert len(keyed) == 3

    def test_resetting_one_key(self, keyed):
        for _ in range(5):
            keyed.allow("ana")
        keyed.reset("ana")
        assert keyed.allow("ana")

    def test_resetting_everything(self, keyed):
        keyed.allow("ana")
        keyed.allow("bruno")
        keyed.reset()
        assert len(keyed) == 0

    def test_contains(self, keyed):
        keyed.allow("ana")
        assert "ana" in keyed and "bruno" not in keyed

    def test_peek_does_not_consume(self, keyed):
        keyed.peek("ana")
        assert all(keyed.allow("ana") for _ in range(5))

    def test_works_with_any_algorithm(self, clock):
        for factory in (
            lambda: LeakyBucket(3, 3, clock=clock),
            lambda: FixedWindow(3, 60, clock=clock),
            lambda: SlidingWindowLog(3, 60, clock=clock),
        ):
            keyed = KeyedLimiter(factory, clock=clock)
            assert sum(keyed.allow("ana") for _ in range(5)) == 3

    @pytest.mark.parametrize("idle,maximum", [(0, None), (-1, None), (60, 0)])
    def test_invalid_construction(self, idle, maximum, clock):
        with pytest.raises(ValueError):
            KeyedLimiter(
                lambda: TokenBucket(5, clock=clock),
                clock=clock,
                idle_seconds=idle,
                max_keys=maximum,
            )

    def test_concurrent_keys_are_tracked_correctly(self, clock):
        keyed = KeyedLimiter(lambda: TokenBucket(100, 100, clock=clock), clock=clock)

        def hammer(key):
            for _ in range(50):
                keyed.allow(key)

        threads = [threading.Thread(target=hammer, args=(f"k{i}",)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(keyed) == 8

    def test_concurrent_access_to_one_key_never_exceeds_the_limit(self, clock):
        keyed = KeyedLimiter(lambda: TokenBucket(100, 100, clock=clock), clock=clock)
        granted = []
        lock = threading.Lock()

        def hammer():
            for _ in range(50):
                if keyed.allow("shared"):
                    with lock:
                        granted.append(1)

        threads = [threading.Thread(target=hammer) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(granted) == 100


class TestTieredLimiter:
    @pytest.fixture
    def tiered(self, clock):
        return TieredLimiter(
            [Tier("free", 2, 2), Tier("pro", 10, 10), Tier("enterprise", 100, 100)],
            default_tier="free",
            clock=clock,
        )

    def test_an_unassigned_key_gets_the_default(self, tiered):
        assert tiered.tier_of("anyone") == "free"
        assert sum(tiered.allow("anyone") for _ in range(5)) == 2

    def test_an_assigned_key_gets_its_tier(self, tiered):
        tiered.assign("ana", "pro")
        assert sum(tiered.allow("ana") for _ in range(20)) == 10

    def test_tiers_are_independent(self, tiered):
        tiered.assign("ana", "pro")
        for _ in range(10):
            tiered.allow("ana")
        assert not tiered.allow("ana")
        assert tiered.allow("bruno")

    def test_upgrading_grants_the_new_allowance_at_once(self, tiered):
        """Carrying an exhausted free bucket into a paid plan would make the
        upgrade do nothing until it refilled."""
        for _ in range(2):
            tiered.allow("ana")
        assert not tiered.allow("ana")
        tiered.assign("ana", "pro")
        assert sum(tiered.allow("ana") for _ in range(10)) == 10

    def test_downgrading_applies_the_smaller_allowance(self, tiered):
        tiered.assign("ana", "pro")
        for _ in range(10):
            tiered.allow("ana")
        tiered.assign("ana", "free")
        assert sum(tiered.allow("ana") for _ in range(5)) == 2

    def test_reassigning_the_same_tier_does_not_refill(self, tiered):
        """Only a real change resets; otherwise a client could refill by
        re-sending its own tier."""
        tiered.assign("ana", "pro")
        for _ in range(10):
            tiered.allow("ana")
        tiered.assign("ana", "pro")
        assert not tiered.allow("ana")

    def test_an_unknown_tier_is_refused(self, tiered):
        with pytest.raises(ValueError, match="unknown tier"):
            tiered.assign("ana", "platinum")

    def test_a_missing_default_is_refused(self, clock):
        with pytest.raises(ValueError, match="not among the tiers"):
            TieredLimiter([Tier("free", 2)], default_tier="pro", clock=clock)

    def test_accepts_a_mapping(self, clock):
        tiered = TieredLimiter(
            {"free": Tier("free", 2, 2)}, default_tier="free", clock=clock
        )
        assert sum(tiered.allow("ana") for _ in range(5)) == 2

    def test_reset_clears_the_assignment(self, tiered):
        tiered.assign("ana", "pro")
        tiered.reset("ana")
        assert tiered.tier_of("ana") == "free"

    def test_peek_does_not_consume(self, tiered):
        tiered.assign("ana", "pro")
        tiered.peek("ana")
        assert sum(tiered.allow("ana") for _ in range(10)) == 10


class TestCompositeLimiter:
    def test_both_limits_must_pass(self, clock):
        composite = CompositeLimiter(
            [TokenBucket(10, 10, clock=clock), FixedWindow(100, 3600, clock=clock)]
        )
        assert sum(composite.allow() for _ in range(20)) == 10

    def test_the_tighter_limit_governs(self, clock):
        composite = CompositeLimiter(
            [TokenBucket(100, 100, clock=clock), FixedWindow(5, 3600, clock=clock)]
        )
        assert sum(composite.allow() for _ in range(20)) == 5

    def test_a_refused_request_charges_nothing(self, clock):
        """Checking in order and consuming as it goes would charge the first
        limit for a request the second refuses."""
        fast = TokenBucket(100, 100, clock=clock)
        slow = FixedWindow(2, 3600, clock=clock)
        composite = CompositeLimiter([fast, slow])

        for _ in range(5):
            composite.allow()

        # Only the two that passed were charged to the fast limiter.
        assert fast.tokens == pytest.approx(98)

    def test_an_allowed_request_charges_every_limit(self, clock):
        fast = TokenBucket(100, 100, clock=clock)
        slow = FixedWindow(50, 3600, clock=clock)
        composite = CompositeLimiter([fast, slow])
        composite.allow()
        assert fast.tokens == pytest.approx(99)
        assert slow.peek().remaining == pytest.approx(49)

    def test_the_longest_wait_is_reported(self, clock):
        """Satisfying the shortest wait still leaves the request refused."""
        composite = CompositeLimiter(
            [TokenBucket(10, 1, clock=clock), FixedWindow(1, 3600, clock=clock)]
        )
        composite.allow()
        decision = composite.acquire()
        assert decision.retry_after == pytest.approx(3600)

    def test_waiting_the_stated_time_works(self, clock):
        composite = CompositeLimiter(
            [TokenBucket(10, 2, clock=clock), FixedWindow(5, 60, clock=clock)]
        )
        for _ in range(2):
            composite.allow()
        clock.advance(composite.acquire().retry_after)
        assert composite.allow()

    def test_the_blocking_limit_is_named(self, clock):
        composite = CompositeLimiter(
            [TokenBucket(100, 100, clock=clock), FixedWindow(1, 3600, clock=clock)],
            names=["per-second", "per-hour"],
        )
        composite.allow()
        assert composite.blocking_limit() == "per-hour"

    def test_nothing_blocks_when_everything_passes(self, clock):
        composite = CompositeLimiter([TokenBucket(10, 10, clock=clock)])
        assert composite.blocking_limit() is None

    def test_remaining_is_the_scarcest(self, clock):
        """Caught a real bug: the returned remaining came from the peek taken
        before any limit was charged, so it was always one too high."""
        composite = CompositeLimiter(
            [TokenBucket(100, 100, clock=clock), FixedWindow(5, 3600, clock=clock)]
        )
        assert composite.acquire().remaining == pytest.approx(4)

    def test_remaining_counts_down_across_calls(self, clock):
        composite = CompositeLimiter(
            [TokenBucket(100, 100, clock=clock), FixedWindow(5, 3600, clock=clock)]
        )
        assert [composite.acquire().remaining for _ in range(3)] == [4, 3, 2]

    def test_a_peek_reports_what_is_left_without_charging(self, clock):
        composite = CompositeLimiter(
            [TokenBucket(100, 100, clock=clock), FixedWindow(5, 3600, clock=clock)]
        )
        composite.acquire()
        assert composite.peek().remaining == pytest.approx(4)

    def test_reset_clears_every_limit(self, clock):
        composite = CompositeLimiter(
            [TokenBucket(2, 2, clock=clock), FixedWindow(2, 3600, clock=clock)]
        )
        for _ in range(2):
            composite.allow()
        composite.reset()
        assert composite.allow()

    def test_an_empty_composite_is_refused(self):
        with pytest.raises(ValueError, match="at least one limiter"):
            CompositeLimiter([])

    def test_mismatched_names_are_refused(self, clock):
        with pytest.raises(ValueError, match="must match"):
            CompositeLimiter([TokenBucket(1, clock=clock)], names=["a", "b"])

    def test_peek_consumes_nothing_anywhere(self, clock):
        fast = TokenBucket(10, 10, clock=clock)
        composite = CompositeLimiter([fast, FixedWindow(10, 60, clock=clock)])
        composite.peek()
        assert fast.tokens == 10

    def test_three_limits_compose(self, clock):
        composite = CompositeLimiter(
            [
                TokenBucket(100, 100, clock=clock),
                FixedWindow(50, 60, clock=clock),
                SlidingWindowLog(3, 3600, clock=clock),
            ],
            names=["burst", "minute", "hour"],
        )
        assert sum(composite.allow() for _ in range(10)) == 3
        assert composite.blocking_limit() == "hour"
