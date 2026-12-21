import unittest

from repo_ready.swarm_utils_circuit_breaker_state_machine import (
    CircuitBreaker,
    CircuitBreakerError,
    CircuitState,
)


def make(
    failure_threshold: int = 3,
    recovery_timeout: float = 10,
    success_threshold: int = 1,
    probe_limit: int = 1,
) -> CircuitBreaker:
    return CircuitBreaker(
        failure_threshold=failure_threshold,
        recovery_timeout=recovery_timeout,
        success_threshold=success_threshold,
        probe_limit=probe_limit,
    )


def trip(cb: CircuitBreaker, now: float = 0) -> None:
    for _ in range(cb.failure_threshold):
        assert cb.allow(now)
        cb.record_failure(now)


class TestCircuitBreaker(unittest.TestCase):
    def test_starts_closed_and_allows(self) -> None:
        cb = make()
        self.assertIs(cb.state, CircuitState.CLOSED)
        self.assertTrue(cb.allow(0))

    def test_trips_after_consecutive_misses(self) -> None:
        cb = make()
        cb.record_failure(0)
        cb.record_failure(1)
        self.assertIs(cb.state, CircuitState.CLOSED)
        self.assertIs(cb.record_failure(2), CircuitState.OPEN)
        self.assertFalse(cb.allow(2))
        self.assertEqual(cb.snapshot().opened_at, 2.0)

    def test_hit_resets_miss_counter(self) -> None:
        cb = make()
        cb.record_failure(0)
        cb.record_failure(0)
        cb.record_success(0)
        self.assertEqual(cb.snapshot().consecutive_misses, 0)
        cb.record_failure(0)
        cb.record_failure(0)
        self.assertIs(cb.state, CircuitState.CLOSED)

    def test_open_rejects_until_timeout(self) -> None:
        cb = make()
        trip(cb, 0)
        self.assertFalse(cb.allow(9.99))
        self.assertIs(cb.current_state(9.99), CircuitState.OPEN)
        self.assertTrue(cb.allow(10))
        self.assertIs(cb.state, CircuitState.HALF_OPEN)

    def test_half_open_probe_limit(self) -> None:
        cb = make(probe_limit=2, success_threshold=2)
        trip(cb)
        self.assertTrue(cb.allow(10))
        self.assertTrue(cb.allow(10))
        self.assertFalse(cb.allow(10))
        self.assertEqual(cb.snapshot().probes_in_flight, 2)

    def test_half_open_success_closes(self) -> None:
        cb = make()
        trip(cb)
        self.assertTrue(cb.allow(10))
        self.assertIs(cb.record_success(11), CircuitState.CLOSED)
        snap = cb.snapshot()
        self.assertEqual(snap.consecutive_misses, 0)
        self.assertIsNone(snap.opened_at)
        self.assertTrue(cb.allow(11))

    def test_half_open_needs_success_threshold(self) -> None:
        cb = make(success_threshold=2, probe_limit=2)
        trip(cb)
        cb.allow(10)
        cb.allow(10)
        self.assertIs(cb.record_success(10), CircuitState.HALF_OPEN)
        self.assertIs(cb.record_success(10), CircuitState.CLOSED)

    def test_half_open_failure_reopens_with_new_timer(self) -> None:
        cb = make()
        trip(cb)
        cb.allow(10)
        self.assertIs(cb.record_failure(12), CircuitState.OPEN)
        self.assertEqual(cb.snapshot().opened_at, 12.0)
        self.assertFalse(cb.allow(21.9))
        self.assertTrue(cb.allow(22))

    def test_zero_timeout_goes_half_open_immediately(self) -> None:
        cb = make(recovery_timeout=0)
        trip(cb, 5)
        self.assertIs(cb.current_state(5), CircuitState.HALF_OPEN)

    def test_full_cycle_is_deterministic(self) -> None:
        steps = [(0, False), (1, False), (2, False), (5, True), (12, False), (23, True)]

        def run() -> list[str]:
            cb = make()
            out = []
            for t, ok in steps:
                if cb.allow(t):
                    if ok:
                        cb.record_success(t)
                    else:
                        cb.record_failure(t)
                out.append(cb.current_state(t).value)
            return out

        # Open at t=2; t=12 half-open probe misses and re-opens;
        # t=23 half-open probe hits and closes.
        expected = ["closed", "closed", "open", "open", "open", "closed"]
        self.assertEqual(run(), expected)
        self.assertEqual(run(), expected)

    def test_reset(self) -> None:
        cb = make()
        trip(cb)
        cb.reset()
        snap = cb.snapshot()
        self.assertIs(snap.state, CircuitState.CLOSED)
        self.assertEqual(snap.consecutive_misses, 0)
        self.assertTrue(cb.allow(0))

    def test_results_ignored_while_open(self) -> None:
        cb = make()
        trip(cb)
        self.assertIs(cb.record_success(1), CircuitState.OPEN)
        self.assertIs(cb.record_failure(1), CircuitState.OPEN)
        self.assertEqual(cb.snapshot().opened_at, 0.0)

    def test_invalid_config(self) -> None:
        bad = [
            {"failure_threshold": 0},
            {"failure_threshold": True},
            {"failure_threshold": 1.5},
            {"recovery_timeout": -1},
            {"recovery_timeout": float("nan")},
            {"recovery_timeout": "5"},
            {"success_threshold": 0},
            {"probe_limit": 0},
            {"success_threshold": 3, "probe_limit": 2},
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(CircuitBreakerError):
                CircuitBreaker(**kw)  # type: ignore[arg-type]

    def test_invalid_now(self) -> None:
        cb = make()
        for value in (float("inf"), float("nan"), "1", None, True):
            for fn in (cb.allow, cb.record_success, cb.record_failure, cb.current_state):
                with self.subTest(value=value, fn=fn.__name__):
                    with self.assertRaises(CircuitBreakerError):
                        fn(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CircuitBreakerError, ValueError))


if __name__ == "__main__":
    unittest.main()
