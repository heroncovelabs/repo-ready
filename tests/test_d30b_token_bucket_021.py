import unittest
from fractions import Fraction

from repo_ready.d30b_token_bucket_021 import (
    AcquireResult,
    BucketSpec,
    BucketState,
    Decision,
    MultiKeyTokenBucket,
    Request,
    replay,
)


def make(capacity: int = 3, amount: int = 1, period: int = 2) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(BucketSpec(capacity, amount, period))


class TestBucketSpec(unittest.TestCase):
    def test_rate_is_exact_fraction(self) -> None:
        self.assertEqual(BucketSpec(5, 3, 4).rate, Fraction(3, 4))

    def test_rejects_wrong_types(self) -> None:
        for args in ((1.0, 1, 1), ("3", 1, 1), (None, 1, 1), (True, 1, 1), (3, 1, False)):
            with self.subTest(args=args):
                with self.assertRaises(TypeError):
                    BucketSpec(*args)

    def test_rejects_out_of_range(self) -> None:
        for args in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (-1, 1, 1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    BucketSpec(*args)

    def test_accepts_huge_integers(self) -> None:
        spec = BucketSpec(10**30, 1, 10**30)
        self.assertEqual(spec.rate, Fraction(1, 10**30))


class TestConstruction(unittest.TestCase):
    def test_rejects_non_spec(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_new_key_starts_full(self) -> None:
        bucket = make(capacity=3)
        self.assertEqual(bucket.available("a", 0), Fraction(3))
        self.assertIsNone(bucket.state("a"))


class TestAcquire(unittest.TestCase):
    def test_burst_ceiling_then_denial(self) -> None:
        bucket = make(capacity=2, amount=1, period=10)
        self.assertTrue(bucket.try_acquire("k", 0).allowed)
        self.assertTrue(bucket.try_acquire("k", 0).allowed)
        denied = bucket.try_acquire("k", 0)
        self.assertEqual(denied, AcquireResult(False, Fraction(0), 10))

    def test_refill_is_exact_and_capped(self) -> None:
        bucket = make(capacity=3, amount=1, period=2)
        for _ in range(3):
            bucket.try_acquire("k", 0)
        self.assertEqual(bucket.available("k", 1), Fraction(1, 2))
        self.assertEqual(bucket.available("k", 4), Fraction(2))
        self.assertEqual(bucket.available("k", 1000), Fraction(3))

    def test_partial_refill_accumulates(self) -> None:
        bucket = make(capacity=5, amount=1, period=3)
        for _ in range(5):
            bucket.try_acquire("k", 0)
        self.assertFalse(bucket.try_acquire("k", 2).allowed)  # 2/3 token
        result = bucket.try_acquire("k", 3)  # 1 token total
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, Fraction(0))

    def test_cost_consumes_multiple_tokens(self) -> None:
        bucket = make(capacity=5)
        result = bucket.try_acquire("k", 0, cost=4)
        self.assertEqual(result, AcquireResult(True, Fraction(1), 0))

    def test_denied_request_does_not_consume(self) -> None:
        bucket = make(capacity=2, amount=1, period=1)
        bucket.try_acquire("k", 0, cost=2)
        self.assertFalse(bucket.try_acquire("k", 0, cost=1).allowed)
        self.assertEqual(bucket.available("k", 1), Fraction(1))

    def test_state_is_recorded(self) -> None:
        bucket = make(capacity=4)
        bucket.try_acquire("k", 7, cost=1)
        self.assertEqual(bucket.state("k"), BucketState(Fraction(3), 7))


class TestWaitTime(unittest.TestCase):
    def test_zero_when_allowed(self) -> None:
        bucket = make(capacity=2)
        self.assertEqual(bucket.wait_time("k", 2, 0), 0)

    def test_ceiling_of_missing_tokens(self) -> None:
        bucket = make(capacity=3, amount=1, period=2)
        for _ in range(3):
            bucket.try_acquire("k", 0)
        # need 1 token at 1 token / 2 ticks -> 2 ticks
        self.assertEqual(bucket.wait_time("k", 1, 0), 2)
        # need 2 tokens -> 4 ticks
        self.assertEqual(bucket.wait_time("k", 2, 0), 4)
        # after 1 tick we hold 1/2, need 1/2 more -> 1 tick
        self.assertEqual(bucket.wait_time("k", 1, 1), 1)

    def test_wait_time_matches_acquire_retry_after(self) -> None:
        bucket = make(capacity=3, amount=2, period=5)
        for _ in range(3):
            bucket.try_acquire("k", 0)
        wait = bucket.wait_time("k", 2, 0)
        self.assertFalse(bucket.try_acquire("k", 0, cost=2).allowed)
        self.assertTrue(bucket.try_acquire("k", wait, cost=2).allowed)

    def test_queries_do_not_mutate(self) -> None:
        bucket = make(capacity=2)
        bucket.try_acquire("k", 0)
        before = bucket.state("k")
        bucket.available("k", 50)
        bucket.wait_time("k", 2, 50)
        self.assertEqual(bucket.state("k"), before)


class TestMultiKey(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        bucket = make(capacity=1, amount=1, period=100)
        self.assertTrue(bucket.try_acquire("a", 0).allowed)
        self.assertFalse(bucket.try_acquire("a", 0).allowed)
        self.assertTrue(bucket.try_acquire("b", 0).allowed)

    def test_keys_sorted(self) -> None:
        bucket = make()
        for key in ("zeta", "alpha", "mid"):
            bucket.try_acquire(key, 0)
        self.assertEqual(bucket.keys(), ["alpha", "mid", "zeta"])

    def test_empty_limiter_has_no_keys(self) -> None:
        self.assertEqual(make().keys(), [])


class TestClockAndArgumentErrors(unittest.TestCase):
    def test_clock_moving_backwards_raises(self) -> None:
        bucket = make()
        bucket.try_acquire("k", 10)
        with self.assertRaises(ValueError):
            bucket.try_acquire("k", 9)
        with self.assertRaises(ValueError):
            bucket.available("k", 9)
        with self.assertRaises(ValueError):
            bucket.wait_time("k", 1, 9)

    def test_clock_going_backwards_on_other_key_is_fine(self) -> None:
        bucket = make()
        bucket.try_acquire("a", 10)
        self.assertTrue(bucket.try_acquire("b", 0).allowed)

    def test_cost_above_capacity_raises(self) -> None:
        bucket = make(capacity=3)
        with self.assertRaises(ValueError):
            bucket.try_acquire("k", 0, cost=4)
        with self.assertRaises(ValueError):
            bucket.wait_time("k", 4, 0)

    def test_cost_must_be_positive_int(self) -> None:
        bucket = make()
        for cost in (0, -1, 1.0, True, "1", None, [1]):
            with self.subTest(cost=cost):
                with self.assertRaises((TypeError, ValueError)):
                    bucket.try_acquire("k", 0, cost=cost)  # type: ignore[arg-type]

    def test_cost_wrong_type_is_type_error(self) -> None:
        bucket = make()
        for cost in (1.0, "1", None, [1]):
            with self.subTest(cost=cost):
                with self.assertRaises(TypeError):
                    bucket.try_acquire("k", 0, cost=cost)  # type: ignore[arg-type]

    def test_now_must_be_non_negative_int(self) -> None:
        bucket = make()
        for now in (-1, 1.5, True, "0", None, [0]):
            with self.subTest(now=now):
                with self.assertRaises((TypeError, ValueError)):
                    bucket.try_acquire("k", now)  # type: ignore[arg-type]
                with self.assertRaises((TypeError, ValueError)):
                    bucket.available("k", now)  # type: ignore[arg-type]

    def test_huge_now_does_not_overflow(self) -> None:
        bucket = make(capacity=2)
        bucket.try_acquire("k", 0, cost=2)
        self.assertEqual(bucket.available("k", 10**40), Fraction(2))

    def test_key_must_be_non_empty_str(self) -> None:
        bucket = make()
        for key in ("", "   ", 3, None, b"k"):
            with self.subTest(key=key):
                with self.assertRaises((TypeError, ValueError)):
                    bucket.try_acquire(key, 0)  # type: ignore[arg-type]

    def test_unhashable_key_is_type_error(self) -> None:
        bucket = make()
        with self.assertRaises(TypeError):
            bucket.try_acquire(["k"], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.state({"k": 1})  # type: ignore[arg-type]


class TestRequestAndReplay(unittest.TestCase):
    def test_request_validation(self) -> None:
        with self.assertRaises(TypeError):
            Request(key=1, cost=1, now=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Request(key="", cost=1, now=0)
        with self.assertRaises(ValueError):
            Request(key="k", cost=0, now=0)
        with self.assertRaises(TypeError):
            Request(key="k", cost=1, now=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Request(key="k", cost=1, now=-1)

    def test_replay_sorts_by_time_then_input_order(self) -> None:
        spec = BucketSpec(1, 1, 10)
        requests = [
            Request("a", 1, 5),
            Request("a", 1, 0),
            Request("b", 1, 0),
        ]
        decisions = replay(spec, requests)
        self.assertEqual(
            [(d.key, d.now) for d in decisions],
            [("a", 0), ("b", 0), ("a", 5)],
        )
        self.assertEqual(
            decisions[0],
            Decision("a", 1, 0, True, Fraction(0), 0),
        )
        self.assertFalse(decisions[2].allowed)
        self.assertEqual(decisions[2].retry_after, 5)

    def test_replay_is_deterministic(self) -> None:
        spec = BucketSpec(2, 1, 3)
        requests = [Request("x", 1, t % 4) for t in range(12)]
        self.assertEqual(replay(spec, requests), replay(spec, list(requests)))

    def test_replay_empty(self) -> None:
        self.assertEqual(replay(BucketSpec(1, 1, 1), []), [])

    def test_replay_rejects_bad_containers(self) -> None:
        spec = BucketSpec(1, 1, 1)
        for requests in (None, "abc", {"a": 1}, (x for x in []), 5):
            with self.subTest(requests=requests):
                with self.assertRaises(TypeError):
                    replay(spec, requests)  # type: ignore[arg-type]

    def test_replay_rejects_bad_records(self) -> None:
        spec = BucketSpec(1, 1, 1)
        bad_records = [
            ("a", 1, 0),
            {"key": "a", "cost": 1, "now": 0},
            None,
            [["a"]],
        ]
        for record in bad_records:
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    replay(spec, [Request("a", 1, 0), record])  # type: ignore[list-item]

    def test_replay_rejects_non_spec(self) -> None:
        with self.assertRaises(TypeError):
            replay(None, [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
