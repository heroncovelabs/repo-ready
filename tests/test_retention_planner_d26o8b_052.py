import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_052 import Artifact, plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


class TestPlanRetention(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self) -> None:
        arts = [art("a", BASE - timedelta(days=2)), art("b", BASE), art("c", BASE - timedelta(days=1))]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["b"])
        self.assertEqual(plan["prune"], ["c", "a"])
        self.assertEqual(plan["reasons"], {"b": ["latest"]})

    def test_min_latest_floor_with_zero_counts(self) -> None:
        arts = [art(f"n{i}", BASE - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, min_latest=3)
        self.assertEqual(plan["keep"], ["n0", "n1", "n2"])
        self.assertEqual(plan["prune"], ["n3", "n4"])

    def test_daily_buckets_keep_newest_per_day(self) -> None:
        arts = [
            art("d1-late", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("d1-early", datetime(2024, 3, 10, 1, 0, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 9, 9, 0, tzinfo=UTC)),
            art("d3", datetime(2024, 3, 8, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["d1-late", "d2"])
        self.assertEqual(plan["prune"], ["d1-early", "d3"])
        self.assertEqual(plan["reasons"]["d1-late"], ["daily"])

    def test_hourly_bucket_boundary(self) -> None:
        arts = [
            art("h10:59", datetime(2024, 3, 10, 10, 59, tzinfo=UTC)),
            art("h10:00", datetime(2024, 3, 10, 10, 0, tzinfo=UTC)),
            art("h09:59", datetime(2024, 3, 10, 9, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, hourly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["h10:59", "h09:59"])
        self.assertEqual(plan["prune"], ["h10:00"])

    def test_weekly_buckets_use_iso_weeks(self) -> None:
        # 2024-03-03 (Sunday) belongs to ISO week 9; 2024-03-04 (Monday) to week 10.
        arts = [
            art("mon", datetime(2024, 3, 4, 8, 0, tzinfo=UTC)),
            art("sun", datetime(2024, 3, 3, 20, 0, tzinfo=UTC)),
            art("prev-sun", datetime(2024, 2, 25, 20, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, weekly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["mon", "sun"])
        self.assertEqual(plan["prune"], ["prev-sun"])

    def test_monthly_buckets_and_year_boundary(self) -> None:
        arts = [
            art("jan-2025", datetime(2025, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec-2024", datetime(2024, 12, 31, 23, 59, tzinfo=UTC)),
            art("dec-2024-early", datetime(2024, 12, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["jan-2025", "dec-2024"])
        self.assertEqual(plan["prune"], ["dec-2024-early"])

    def test_timezone_offsets_are_compared_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        arts = [
            art("local-0130", datetime(2024, 3, 11, 1, 30, tzinfo=plus_two)),
            art("utc-2250", datetime(2024, 3, 10, 22, 50, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["local-0130"])
        self.assertEqual(plan["prune"], ["utc-2250"])

    def test_pinned_artifacts_always_kept_without_using_slots(self) -> None:
        arts = [
            art("old-pin", BASE - timedelta(days=400), pinned=True),
            art("new", BASE),
            art("older", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["new", "old-pin"])
        self.assertEqual(plan["prune"], ["older"])
        self.assertEqual(plan["reasons"]["old-pin"], ["pinned"])

    def test_pinned_newer_artifact_does_not_steal_bucket(self) -> None:
        arts = [art("pin", BASE, pinned=True), art("plain", BASE - timedelta(hours=1))]
        plan = plan_retention(arts, hourly=1, min_latest=0)
        self.assertEqual(plan["keep"], ["pin", "plain"])
        self.assertEqual(plan["reasons"]["plain"], ["hourly"])

    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        arts = [
            art("a", BASE, size=100),
            art("b", BASE - timedelta(days=1), size=250),
            art("c", BASE - timedelta(days=2), size=4000, pinned=True),
            art("d", BASE - timedelta(days=3), size=8),
        ]
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["kept_bytes"], 4100)
        self.assertEqual(plan["reclaimed_bytes"], 258)
        self.assertEqual(plan["prune"], ["b", "d"])

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([]),
            {"keep": [], "prune": [], "kept_bytes": 0, "reclaimed_bytes": 0, "reasons": {}},
        )

    def test_no_pinned_or_floor_artifact_is_pruned(self) -> None:
        arts = [art(f"x{i}", BASE - timedelta(days=i), pinned=(i % 3 == 0)) for i in range(10)]
        plan = plan_retention(arts, min_latest=2)
        protected = {"x0", "x3", "x6", "x9", "x1"}
        self.assertEqual(set(plan["keep"]), protected)
        self.assertTrue(protected.isdisjoint(plan["prune"]))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])
        with self.assertRaises(ValueError):
            plan_retention([art("", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(TypeError):
            plan_retention([], monthly=True)
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a"}])


if __name__ == "__main__":
    unittest.main()
