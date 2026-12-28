import unittest

from repo_ready.d28a_queue_depth_180 import (
    QueueDepthError,
    QueueTier,
    analyze_queues,
    tier_from_mapping,
)


class TestAnalyze(unittest.TestCase):
    def test_happy_path_sorted(self) -> None:
        tiers = [QueueTier("b", 10, 5, 1), QueueTier("a", 10, 6, 3, oldest_wait_s=30)]
        r = analyze_queues(tiers, 4, 1.0, 30)
        self.assertEqual([s.name for s in r.tiers], ["a", "b"])
        self.assertEqual(r.tiers[0].worker_share, 0.75)
        self.assertEqual(r.tiers[0].drain_time_s, 2.0)
        self.assertEqual(r.tiers[1].drain_time_s, 5.0)
        self.assertEqual(r.total_drain_time_s, 5.0)
        self.assertEqual(r.starved, ("a",))
        self.assertEqual(r.tiers[1].utilization, 0.5)

    def test_empty(self) -> None:
        r = analyze_queues([], 1, 1, 1)
        self.assertEqual((r.tiers, r.total_drain_time_s, r.starved), ((), 0.0, ()))

    def test_empty_queue_not_starved_and_boundary(self) -> None:
        r = analyze_queues([QueueTier("a", 1, 0, 1), QueueTier("b", 2, 2, 1, 9.9)], 1, 1, 10)
        self.assertEqual(r.starved, ())
        self.assertEqual(r.tiers[0].drain_time_s, 0.0)

    def test_invalid_args(self) -> None:
        t = [QueueTier("a", 1, 1, 1)]
        for args in [(0, 1, 1), (True, 1, 1), (1, 0, 1), (1, float("nan"), 1), (1, 1, 0), (1, 1, -1)]:
            with self.subTest(args=args), self.assertRaises(QueueDepthError):
                analyze_queues(t, *args)

    def test_duplicates_and_non_tier(self) -> None:
        with self.assertRaises(QueueDepthError):
            analyze_queues([QueueTier("a", 1, 1, 1), QueueTier("a", 1, 1, 1)], 1, 1, 1)
        with self.assertRaises(QueueDepthError):
            analyze_queues([{"name": "a"}], 1, 1, 1)  # type: ignore[list-item]


class TestTier(unittest.TestCase):
    def test_invalid_tiers(self) -> None:
        bad = [
            ("", 1, 0, 1),
            (3, 1, 0, 1),
            ("a", 0, 0, 1),
            ("a", 1, 2, 1),
            ("a", 1, -1, 1),
            ("a", 1.5, 0, 1),
            ("a", 1, 0, 0),
            ("a", 1, 0, float("inf")),
            ("a", 1, 0, "1"),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(QueueDepthError):
                QueueTier(*args)
        with self.assertRaises(QueueDepthError):
            QueueTier("a", 1, 0, 1, oldest_wait_s=-1)
        with self.assertRaises(QueueDepthError):
            QueueTier("a", 1, 0, 1, oldest_wait_s=1)

    def test_from_mapping(self) -> None:
        t = tier_from_mapping({"name": "a", "capacity": 2, "depth": 1, "weight": 2})
        self.assertEqual(t, QueueTier("a", 2, 1, 2))
        for rec in ({"name": "a"}, {"name": "a", "capacity": 2, "depth": 1, "weight": 1, "x": 1}, [], None):
            with self.subTest(rec=rec), self.assertRaises(QueueDepthError):
                tier_from_mapping(rec)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
