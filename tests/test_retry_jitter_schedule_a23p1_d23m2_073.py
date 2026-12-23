import unittest

from repo_ready.retry_jitter_schedule_a23p1_d23m2_073 import (
    backoff_schedule,
    total_delay,
)


class TestBackoff(unittest.TestCase):
    def test_no_jitter(self) -> None:
        self.assertEqual(backoff_schedule(4, 1, 100), [1.0, 2.0, 4.0, 8.0])

    def test_cap(self) -> None:
        self.assertEqual(backoff_schedule(5, 1, 5), [1.0, 2.0, 4.0, 5.0, 5.0])

    def test_factor(self) -> None:
        self.assertEqual(backoff_schedule(3, 2, 100, factor=3), [2.0, 6.0, 18.0])

    def test_zero_attempts(self) -> None:
        self.assertEqual(backoff_schedule(0, 1, 2), [])

    def test_deterministic_seed(self) -> None:
        a = backoff_schedule(6, 1, 10, jitter=0.5, seed=7)
        self.assertEqual(a, backoff_schedule(6, 1, 10, jitter=0.5, seed=7))
        self.assertNotEqual(a, backoff_schedule(6, 1, 10, jitter=0.5, seed=8))

    def test_jitter_bounds(self) -> None:
        plain = backoff_schedule(10, 1, 20)
        jit = backoff_schedule(10, 1, 20, jitter=0.25, seed=3)
        for p, j in zip(plain, jit):
            self.assertLessEqual(j, p)
            self.assertGreaterEqual(j, p * 0.75)

    def test_full_jitter_never_exceeds_cap(self) -> None:
        for d in backoff_schedule(50, 1, 3, jitter=1.0, seed=1):
            self.assertTrue(0 <= d <= 3)

    def test_huge_attempts_no_overflow(self) -> None:
        out = backoff_schedule(2000, 1, 60)
        self.assertEqual(out[-1], 60.0)

    def test_total(self) -> None:
        self.assertEqual(total_delay(3, 1, 100), 7.0)

    def test_errors(self) -> None:
        bad = [
            (-1, 1, 1, {}),
            (1, 0, 1, {}),
            (1, 1, 0, {}),
            (1, 5, 1, {}),
            (1, 1, 2, {"factor": 0.5}),
            (1, 1, 2, {"jitter": -0.1}),
            (1, 1, 2, {"jitter": 1.1}),
            (1, float("nan"), 2, {}),
            (1, 1, float("inf"), {}),
            (1, 1, 2, {"factor": float("nan")}),
        ]
        for a, b, m, kw in bad:
            with self.assertRaises(ValueError, msg=str((a, b, m, kw))):
                backoff_schedule(a, b, m, **kw)

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(True, 1, 2)
        with self.assertRaises(TypeError):
            backoff_schedule(1.5, 1, 2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            backoff_schedule(1, "1", 2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            backoff_schedule(1, 1, 2, seed="x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            backoff_schedule(1, 1, 2, seed=True)


if __name__ == "__main__":
    unittest.main()
