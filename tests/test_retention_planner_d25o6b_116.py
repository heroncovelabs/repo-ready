import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_116 import plan_retention

UTC = timezone.utc


def art(name, when, size=100, pinned=None):
    item = {"name": name, "timestamp": when, "size_bytes": size}
    if pinned is not None:
        item["pinned"] = pinned
    return item


class TestHourlyDailyBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_of_each_recent_hour(self) -> None:
        arts = [
            art("a", datetime(2024, 3, 15, 10, 50, tzinfo=UTC), 10),
            art("b", datetime(2024, 3, 15, 10, 5, tzinfo=UTC), 20),
            art("c", datetime(2024, 3, 15, 9, 30, tzinfo=UTC), 30),
            art("d", datetime(2024, 3, 15, 8, 10, tzinfo=UTC), 40),
        ]
        plan = plan_retention(arts, hourly=2, min_keep=0)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b", "d"])
        self.assertEqual(plan["reclaimed_bytes"], 60)

    def test_daily_keeps_newest_of_each_recent_day(self) -> None:
        arts = [
            art("a", datetime(2024, 3, 15, 10, 0, tzinfo=UTC), 1),
            art("b", datetime(2024, 3, 15, 9, 0, tzinfo=UTC), 2),
            art("c", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC), 4),
            art("d", datetime(2024, 3, 13, 12, 0, tzinfo=UTC), 8),
        ]
        plan = plan_retention(arts, daily=2, min_keep=0)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b", "d"])
        self.assertEqual(plan["reclaimed_bytes"], 10)

    def test_day_bucket_uses_utc_not_local_offset(self) -> None:
        # 2024-03-14 22:30 at UTC-05:00 is 2024-03-15 03:30 UTC.
        local = timezone(timedelta(hours=-5))
        arts = [
            art("early", datetime(2024, 3, 15, 0, 0, tzinfo=UTC), 1),
            art("late", datetime(2024, 3, 14, 22, 30, tzinfo=local), 2),
        ]
        plan = plan_retention(arts, daily=1, min_keep=0)
        self.assertEqual(plan["keep"], ["late"])
        self.assertEqual(plan["prune"], ["early"])
        self.assertEqual(plan["reclaimed_bytes"], 1)


class TestWeeklyMonthlyBuckets(unittest.TestCase):
    # 2024-03-11 is a Monday, so ISO week 11 runs 03-11 .. 03-17.
    def setUp(self) -> None:
        self.arts = [
            art("a", datetime(2024, 3, 17, 23, 0, tzinfo=UTC), 1),
            art("b", datetime(2024, 3, 11, 0, 30, tzinfo=UTC), 2),
            art("c", datetime(2024, 3, 10, 12, 0, tzinfo=UTC), 4),
        ]

    def test_weekly_one_keeps_only_newest_week(self) -> None:
        plan = plan_retention(self.arts, weekly=1, min_keep=0)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], ["b", "c"])
        self.assertEqual(plan["reclaimed_bytes"], 6)

    def test_weekly_two_keeps_newest_of_previous_week(self) -> None:
        plan = plan_retention(self.arts, weekly=2, min_keep=0)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b"])
        self.assertEqual(plan["reclaimed_bytes"], 2)

    def test_monthly_keeps_newest_of_each_recent_month(self) -> None:
        arts = [
            art("a", datetime(2024, 3, 31, 23, 0, tzinfo=UTC), 1),
            art("b", datetime(2024, 3, 1, 0, 0, tzinfo=UTC), 2),
            art("c", datetime(2024, 2, 29, 10, 0, tzinfo=UTC), 4),
        ]
        plan = plan_retention(arts, monthly=2, min_keep=0)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b"])
        self.assertEqual(plan["reclaimed_bytes"], 2)


class TestSafetyFloorAndPins(unittest.TestCase):
    def setUp(self) -> None:
        self.arts = [
            art("new", datetime(2024, 3, 15, 12, 0, tzinfo=UTC), 10),
            art("mid", datetime(2024, 3, 14, 12, 0, tzinfo=UTC), 20),
            art("old", datetime(2024, 3, 1, 12, 0, tzinfo=UTC), 40),
        ]

    def test_zero_counts_still_keep_latest_one_by_default(self) -> None:
        plan = plan_retention(self.arts)
        self.assertEqual(plan["keep"], ["new"])
        self.assertEqual(plan["prune"], ["mid", "old"])
        self.assertEqual(plan["reclaimed_bytes"], 60)

    def test_min_keep_protects_latest_n(self) -> None:
        plan = plan_retention(self.arts, min_keep=2)
        self.assertEqual(plan["keep"], ["new", "mid"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reclaimed_bytes"], 40)

    def test_safety_floor_never_marked_for_deletion(self) -> None:
        plan = plan_retention(self.arts, min_keep=2)
        self.assertFalse({"new", "mid"} & set(plan["prune"]))
        self.assertEqual(sorted(plan["keep"] + plan["prune"]), ["mid", "new", "old"])

    def test_min_keep_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(self.arts, min_keep=10)
        self.assertEqual(plan["keep"], ["new", "mid", "old"])
        self.assertEqual(plan["prune"], [])
        self.assertEqual(plan["reclaimed_bytes"], 0)

    def test_min_keep_zero_with_zero_counts_prunes_all(self) -> None:
        plan = plan_retention(self.arts, min_keep=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["new", "mid", "old"])
        self.assertEqual(plan["reclaimed_bytes"], 70)

    def test_pinned_artifact_survives_zero_retention(self) -> None:
        arts = [dict(item) for item in self.arts]
        arts[2]["pinned"] = True
        plan = plan_retention(arts, min_keep=0)
        self.assertEqual(plan["keep"], ["old"])
        self.assertEqual(plan["prune"], ["new", "mid"])
        self.assertEqual(plan["pinned"], ["old"])
        self.assertEqual(plan["reclaimed_bytes"], 30)

    def test_pinned_flag_defaults_to_false(self) -> None:
        plan = plan_retention(self.arts, min_keep=0)
        self.assertEqual(plan["pinned"], [])

    def test_pinned_never_marked_for_deletion(self) -> None:
        arts = [
            art("p1", datetime(2020, 1, 1, tzinfo=UTC), 5, pinned=True),
            art("p2", datetime(2020, 1, 2, tzinfo=UTC), 7, pinned=True),
            art("x", datetime(2024, 3, 15, tzinfo=UTC), 11, pinned=False),
            art("y", datetime(2024, 3, 14, tzinfo=UTC), 13),
        ]
        plan = plan_retention(arts, hourly=1, daily=1, weekly=1, monthly=1, min_keep=0)
        self.assertEqual(plan["keep"], ["x", "p2", "p1"])
        self.assertEqual(plan["prune"], ["y"])
        self.assertEqual(plan["pinned"], ["p2", "p1"])
        self.assertFalse(set(plan["pinned"]) & set(plan["prune"]))
        self.assertEqual(plan["reclaimed_bytes"], 13)


class TestEmptyAndValidation(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], daily=3),
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "pinned": []},
        )

    def test_zero_size_artifacts_reclaim_nothing(self) -> None:
        plan = plan_retention(
            [art("a", datetime(2024, 1, 1, tzinfo=UTC), 0), art("b", datetime(2023, 1, 1, tzinfo=UTC), 0)],
            min_keep=0,
        )
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["reclaimed_bytes"], 0)

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1), 1)])

    def test_non_datetime_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-01-01", 1)])

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), -1)])

    def test_non_integer_size_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), 1.5)])

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", datetime(2024, 1, 1, tzinfo=UTC), 1)])

    def test_non_string_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": 3, "timestamp": datetime(2024, 1, 1, tzinfo=UTC), "size_bytes": 1}])

    def test_duplicate_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [art("a", datetime(2024, 1, 1, tzinfo=UTC), 1), art("a", datetime(2024, 1, 2, tzinfo=UTC), 1)]
            )

    def test_non_bool_pinned_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), 1, pinned="yes")])

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], hourly=-1)

    def test_bool_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], daily=True)

    def test_non_mapping_artifact_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["build-1"])

    def test_string_artifacts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("build-1")


if __name__ == "__main__":
    unittest.main()
