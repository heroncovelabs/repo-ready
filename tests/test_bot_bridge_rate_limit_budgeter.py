import unittest

from repo_ready.bot_bridge_rate_limit_budgeter import (
    BucketConfig,
    RateLimitBudgetError,
    RateLimitBudgeter,
    plan_schedule,
)

CFG = BucketConfig(capacity=3, refill_tokens=1, refill_interval_ms=1000)


class BucketConfigTests(unittest.TestCase):
    def test_invalid_values(self) -> None:
        for args in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (True, 1, 1), (1.5, 1, 1)]:
            with self.assertRaises(RateLimitBudgetError):
                BucketConfig(*args)


class AcquireTests(unittest.TestCase):
    def test_burst_then_deny(self) -> None:
        b = RateLimitBudgeter({"public repo": CFG})
        results = [b.acquire("public repo", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results], [2, 1, 0, 0])
        self.assertEqual(results[3].retry_after_ms, 1000)

    def test_refill_and_partial_retry(self) -> None:
        b = RateLimitBudgeter({"e": CFG})
        for _ in range(3):
            b.acquire("e", 0)
        d = b.acquire("e", 400)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_ms, 600)
        self.assertTrue(b.acquire("e", 1000).allowed)
        self.assertFalse(b.acquire("e", 1000).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        b = RateLimitBudgeter({"e": CFG})
        b.acquire("e", 0)
        self.assertEqual(b.snapshot("e", 100000).tokens, 3)

    def test_fractional_rate_exact(self) -> None:
        cfg = BucketConfig(capacity=2, refill_tokens=2, refill_interval_ms=3)
        b = RateLimitBudgeter({"e": cfg})
        b.acquire("e", 0, 2)
        d = b.acquire("e", 0)
        self.assertEqual(d.retry_after_ms, 2)
        self.assertFalse(b.acquire("e", 1).allowed)
        self.assertTrue(b.acquire("e", 2).allowed)

    def test_cost_greater_than_one(self) -> None:
        b = RateLimitBudgeter({"e": CFG})
        d = b.acquire("e", 0, 3)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 0)
        self.assertEqual(b.acquire("e", 0, 2).retry_after_ms, 2000)

    def test_cost_exceeding_capacity_raises(self) -> None:
        b = RateLimitBudgeter({"e": CFG})
        with self.assertRaises(RateLimitBudgetError):
            b.acquire("e", 0, 4)
        self.assertEqual(b.snapshot("e", 0).denied_count, 1)

    def test_endpoints_independent(self) -> None:
        b = RateLimitBudgeter({"private repo": CFG, "public repo": CFG})
        for _ in range(3):
            b.acquire("private repo", 0)
        self.assertTrue(b.acquire("public repo", 0).allowed)
        self.assertEqual(b.endpoints(), ("private repo", "public repo"))


class ValidationTests(unittest.TestCase):
    def test_invalid_inputs(self) -> None:
        b = RateLimitBudgeter({"e": CFG})
        bad = [
            lambda: b.acquire("missing", 0),
            lambda: b.acquire("", 0),
            lambda: b.acquire(5, 0),  # type: ignore[arg-type]
            lambda: b.acquire("e", -1),
            lambda: b.acquire("e", 1.5),  # type: ignore[arg-type]
            lambda: b.acquire("e", 0, 0),
            lambda: b.acquire("e", 0, True),
            lambda: b.register("e", CFG),
            lambda: b.register("x", "nope"),  # type: ignore[arg-type]
            lambda: RateLimitBudgeter(start_ms=-1),
        ]
        for call in bad:
            with self.assertRaises(RateLimitBudgetError):
                call()

    def test_time_must_not_go_backwards(self) -> None:
        b = RateLimitBudgeter({"e": CFG})
        b.acquire("e", 500)
        with self.assertRaises(RateLimitBudgetError):
            b.acquire("e", 499)


class SnapshotTests(unittest.TestCase):
    def test_counts_and_sorted(self) -> None:
        b = RateLimitBudgeter({"b": CFG, "a": CFG})
        for _ in range(4):
            b.acquire("a", 0)
        snaps = b.snapshots(0)
        self.assertEqual([s.endpoint for s in snaps], ["a", "b"])
        self.assertEqual((snaps[0].allowed_count, snaps[0].denied_count), (3, 1))
        self.assertEqual(snaps[1].tokens, 3)

    def test_late_registered_bucket_starts_full(self) -> None:
        b = RateLimitBudgeter({"a": CFG})
        b.acquire("a", 5000)
        b.register("late", CFG)
        self.assertEqual(b.snapshot("late", 5000).tokens, 3)


class ScheduleTests(unittest.TestCase):
    def test_deterministic_replay(self) -> None:
        times = [0, 0, 0, 0, 1000, 1500, 2000, 2000]
        first = plan_schedule(CFG, times)
        self.assertEqual(first, plan_schedule(CFG, times))
        self.assertEqual(
            [d.allowed for d in first],
            [True, True, True, False, True, False, True, False],
        )


if __name__ == "__main__":
    unittest.main()
