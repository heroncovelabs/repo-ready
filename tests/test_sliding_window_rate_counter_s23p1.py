import unittest

from repo_ready.sliding_window_rate_counter_s23p1 import SlidingWindowRateCounter


class TestCounter(unittest.TestCase):
    def make(self) -> SlidingWindowRateCounter:
        return SlidingWindowRateCounter(10, 5)  # 2s buckets

    def test_properties(self) -> None:
        c = self.make()
        self.assertEqual(c.window_s, 10.0)
        self.assertEqual(c.buckets, 5)

    def test_record_and_count(self) -> None:
        c = self.make()
        self.assertEqual(c.record(0), 1)
        self.assertEqual(c.record(1, 3), 4)
        self.assertEqual(c.count(1.5), 4)

    def test_expiry_by_bucket(self) -> None:
        c = self.make()
        c.record(0)
        c.record(3)
        self.assertEqual(c.count(9.9), 2)
        self.assertEqual(c.count(10), 1)  # bucket 0 expired
        self.assertEqual(c.count(12), 0)

    def test_snapshot(self) -> None:
        c = self.make()
        c.record(1)
        c.record(5, 2)
        self.assertEqual(c.snapshot(), [(0, 1), (2, 2)])
        c.count(30)
        self.assertEqual(c.snapshot(), [])

    def test_allow(self) -> None:
        c = self.make()
        self.assertTrue(c.allow(0, 2))
        self.assertTrue(c.allow(1, 2))
        self.assertFalse(c.allow(2, 2))
        self.assertTrue(c.allow(10, 2))

    def test_errors(self) -> None:
        for args in [(0, 5), (-1, 5), (float("nan"), 5), (float("inf"), 5), (10, 0)]:
            with self.assertRaises(ValueError):
                SlidingWindowRateCounter(*args)
        for args in [("1", 5), (True, 5), (10, 2.5), (10, True)]:
            with self.assertRaises(TypeError):
                SlidingWindowRateCounter(*args)  # type: ignore[arg-type]
        c = self.make()
        with self.assertRaises(ValueError):
            c.record(-1)
        with self.assertRaises(ValueError):
            c.record(float("nan"))
        with self.assertRaises(TypeError):
            c.record("1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            c.record(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            c.record(1, 0)
        with self.assertRaises(TypeError):
            c.record(1, 1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            c.allow(1, 0)
        with self.assertRaises(TypeError):
            c.allow(1, True)  # type: ignore[arg-type]

    def test_backwards(self) -> None:
        c = self.make()
        c.record(5)
        with self.assertRaises(ValueError):
            c.record(4)
        with self.assertRaises(ValueError):
            c.count(4)
        self.assertEqual(c.count(5), 1)


if __name__ == "__main__":
    unittest.main()
