import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_116 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)  # Friday


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "timestamp": when, "size_bytes": size, "pinned": pinned}


class TestPlanRetention(unittest.TestCase):
    def test_zero_counts_prune_everything_unpinned(self) -> None:
        arts = [art("a", BASE, 5), art("b", BASE - timedelta(days=1), 7)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["protected"], [])
        self.assertEqual(plan["reclaimed_bytes"], 12)

    def test_latest_floor_kept_even_with_zero_counts(self) -> None:
        arts = [art("new", BASE, 1), art("mid", BASE - timedelta(days=1), 2), art("old", BASE - timedelta(days=2), 4)]
        plan = plan_retention(arts, latest=2)
        self.assertEqual(plan["keep"], ["new", "mid"])
        self.assertEqual(plan["protected"], ["new", "mid"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reclaimed_bytes"], 4)

    def test_pinned_artifact_always_kept(self) -> None:
        arts = [art("new", BASE, 1), art("pin", BASE - timedelta(days=400), 8, pinned=True)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["pin"])
        self.assertEqual(plan["protected"], ["pin"])
        self.assertEqual(plan["prune"], ["new"])
        self.assertEqual(plan["reclaimed_bytes"], 1)

    def test_pinned_does_not_consume_bucket_slots(self) -> None:
        arts = [art("new", BASE, 3), art("pin", BASE - timedelta(days=60), 5, pinned=True)]
        plan = plan_retention(arts, hourly=1)
        self.assertEqual(plan["keep"], ["new", "pin"])
        self.assertEqual(plan["prune"], [])

    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h12b", datetime(2024, 3, 15, 12, 50, tzinfo=UTC), 1),
            art("h12a", datetime(2024, 3, 15, 12, 10, tzinfo=UTC), 2),
            art("h11", datetime(2024, 3, 15, 11, 59, tzinfo=UTC), 4),
            art("h10", datetime(2024, 3, 15, 10, 0, tzinfo=UTC), 8),
        ]
        plan = plan_retention(arts, hourly=2)
        self.assertEqual(plan["keep"], ["h12b", "h11"])
        self.assertEqual(plan["prune"], ["h12a", "h10"])
        self.assertEqual(plan["reclaimed_bytes"], 10)

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC), 1),
            art("d14", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC), 1),
            art("d13", datetime(2024, 3, 13, 23, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(arts, daily=2)
        self.assertEqual(plan["keep"], ["d15", "d14"])
        self.assertEqual(plan["prune"], ["d13"])

    def test_timezone_aware_non_utc_timestamps_use_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-15 01:30 at +02:00 is 2024-03-14 23:30 UTC, the same UTC day as "y".
        arts = [
            art("x", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two), 1),
            art("y", datetime(2024, 3, 14, 23, 0, tzinfo=UTC), 2),
            art("z", datetime(2024, 3, 13, 12, 0, tzinfo=UTC), 4),
        ]
        plan = plan_retention(arts, daily=2)
        self.assertEqual(plan["keep"], ["x", "z"])
        self.assertEqual(plan["prune"], ["y"])
        self.assertEqual(plan["reclaimed_bytes"], 2)

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-10 (Sunday) belongs to ISO week 10 and 2024-03-11 (Monday) to week 11.
        arts = [
            art("mon11", datetime(2024, 3, 11, 0, 0, tzinfo=UTC), 1),
            art("sun10", datetime(2024, 3, 10, 23, 0, tzinfo=UTC), 1),
            art("sun03", datetime(2024, 3, 3, 9, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(arts, weekly=2)
        self.assertEqual(plan["keep"], ["mon11", "sun10"])
        self.assertEqual(plan["prune"], ["sun03"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("mar31", datetime(2024, 3, 31, 23, 59, tzinfo=UTC), 1),
            art("mar01", datetime(2024, 3, 1, 0, 0, tzinfo=UTC), 1),
            art("feb", datetime(2024, 2, 29, 12, 0, tzinfo=UTC), 1),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(arts, monthly=2)
        self.assertEqual(plan["keep"], ["mar31", "feb"])
        self.assertEqual(plan["prune"], ["mar01", "jan"])

    def test_granularities_combine_as_union(self) -> None:
        arts = [art(f"d{i}", BASE - timedelta(days=i), 1) for i in range(10)]
        plan = plan_retention(arts, daily=2, latest=1)
        self.assertEqual(plan["keep"], ["d0", "d1"])
        plan = plan_retention(arts, daily=1, monthly=1, latest=1)
        self.assertEqual(plan["keep"], ["d0"])

    def test_reclaimed_bytes_sums_pruned_sizes_only(self) -> None:
        arts = [
            art("a", BASE, 100),
            art("b", BASE - timedelta(days=1), 20, pinned=True),
            art("c", BASE - timedelta(days=2), 3),
            art("d", BASE - timedelta(days=3), 0),
        ]
        plan = plan_retention(arts, daily=1)
        self.assertEqual(plan["keep"], ["a", "b"])
        self.assertEqual(plan["prune"], ["c", "d"])
        self.assertEqual(plan["reclaimed_bytes"], 3)

    def test_pinned_and_protected_never_pruned(self) -> None:
        arts = [art(f"p{i}", BASE - timedelta(days=i), i, pinned=(i % 3 == 0)) for i in range(12)]
        plan = plan_retention(arts, monthly=1, latest=2)
        self.assertTrue(set(plan["protected"]).isdisjoint(plan["prune"]))
        for name in ("p0", "p1", "p3", "p6", "p9"):
            self.assertIn(name, plan["keep"])
        self.assertEqual(sorted(plan["keep"] + plan["prune"]), sorted(a["name"] for a in arts))
        self.assertEqual(plan["keep"], ["p0", "p1", "p3", "p6", "p9"])

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], daily=3, latest=2),
            {"keep": [], "prune": [], "protected": [], "reclaimed_bytes": 0},
        )

    def test_name_is_stripped(self) -> None:
        plan = plan_retention([art("  build  ", BASE, 1)], latest=1)
        self.assertEqual(plan["keep"], ["build"])

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention([["a"]])
        with self.assertRaises(ValueError):
            plan_retention([art("", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "timestamp": "2024-01-01", "size_bytes": 1}])
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, size=1.5)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])
        with self.assertRaises(ValueError):
            plan_retention([{**art("a", BASE), "pinned": "yes"}])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE)], daily=-1)
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE)], weekly=True)
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE)], latest=-2)


if __name__ == "__main__":
    unittest.main()
