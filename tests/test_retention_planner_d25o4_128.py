import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_128 import plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 1, pinned: bool | None = None) -> dict:
    record = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        record["pinned"] = pinned
    return record


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


# Newest first: b 10:30, a 10:00, c 09:15, d 08:00 on 2024-01-01.
SAME_DAY = [
    art("b", utc(2024, 1, 1, 10, 30), size=1),
    art("a", utc(2024, 1, 1, 10, 0), size=2),
    art("c", utc(2024, 1, 1, 9, 15), size=4),
    art("d", utc(2024, 1, 1, 8, 0), size=8),
]


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        result = plan_retention(SAME_DAY, hourly=2)
        self.assertEqual(result["keep"], ["b", "c"])
        self.assertEqual(result["prune"], ["a", "d"])
        self.assertEqual(result["protected"], ["b"])

    def test_daily_keeps_single_newest_for_one_day(self) -> None:
        result = plan_retention(SAME_DAY, daily=2)
        self.assertEqual(result["keep"], ["b"])
        self.assertEqual(result["prune"], ["a", "c", "d"])

    def test_monthly_boundary_at_utc_midnight_of_first(self) -> None:
        artifacts = [
            art("jan31", utc(2024, 1, 31, 23, 59)),
            art("feb1", utc(2024, 2, 1, 0, 0)),
            art("jan15", utc(2024, 1, 15, 12, 0)),
        ]
        result = plan_retention(artifacts, monthly=2)
        self.assertEqual(result["keep"], ["feb1", "jan31"])
        self.assertEqual(result["prune"], ["jan15"])

    def test_weekly_boundary_iso_monday_starts_new_week(self) -> None:
        # 2024-01-07 is a Sunday (ISO week 1); 2024-01-08 is Monday (week 2).
        artifacts = [
            art("mon", utc(2024, 1, 8, 1, 0)),
            art("sun", utc(2024, 1, 7, 23, 0)),
        ]
        self.assertEqual(plan_retention(artifacts, weekly=1)["keep"], ["mon"])
        self.assertEqual(plan_retention(artifacts, weekly=2)["keep"], ["mon", "sun"])

    def test_counts_are_limits_not_minimums(self) -> None:
        result = plan_retention(SAME_DAY, hourly=10, daily=10, weekly=10, monthly=10)
        # Hours 10, 9 and 8 each keep their newest; "a" shares hour 10 with "b".
        self.assertEqual(result["keep"], ["b", "c", "d"])
        self.assertEqual(result["prune"], ["a"])


class TestTimezones(unittest.TestCase):
    def test_aware_non_utc_timestamp_is_normalized(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 2024-01-01 23:30 at UTC-5 is 2024-01-02 04:30 UTC.
        artifacts = [
            art("utc_early", utc(2024, 1, 2, 1, 0)),
            art("offset", datetime(2024, 1, 1, 23, 30, tzinfo=minus_five)),
        ]
        result = plan_retention(artifacts, daily=1)
        self.assertEqual(result["keep"], ["offset"])
        self.assertEqual(result["prune"], ["utc_early"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2024, 1, 1))])

    def test_non_datetime_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "x", "created_at": "2024-01-01", "size_bytes": 1}])


class TestPinsAndFloor(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self) -> None:
        result = plan_retention(SAME_DAY)
        self.assertEqual(result["keep"], ["b"])
        self.assertEqual(result["prune"], ["a", "c", "d"])

    def test_latest_floor_is_respected_with_zero_counts(self) -> None:
        result = plan_retention(SAME_DAY, latest=3)
        self.assertEqual(result["keep"], ["b", "a", "c"])
        self.assertEqual(result["prune"], ["d"])

    def test_latest_zero_and_counts_zero_prunes_everything(self) -> None:
        result = plan_retention(SAME_DAY, latest=0)
        self.assertEqual(result["keep"], [])
        self.assertEqual(result["prune"], ["b", "a", "c", "d"])
        self.assertEqual(result["kept_bytes"], 0)
        self.assertEqual(result["reclaimed_bytes"], 15)

    def test_pinned_old_artifact_survives_zero_counts(self) -> None:
        artifacts = [
            art("new", utc(2024, 3, 1), size=10),
            art("old_pin", utc(2020, 1, 1), size=20, pinned=True),
            art("old", utc(2020, 1, 2), size=40),
        ]
        result = plan_retention(artifacts, latest=0)
        self.assertEqual(result["keep"], ["old_pin"])
        self.assertEqual(result["prune"], ["new", "old"])
        self.assertEqual(result["reclaimed_bytes"], 50)
        self.assertEqual(result["protected"], ["old_pin"])

    def test_pinned_artifact_never_marked_for_deletion(self) -> None:
        artifacts = [
            art("n1", utc(2024, 1, 3), size=1),
            art("p", utc(2024, 1, 2), size=2, pinned=True),
            art("n2", utc(2024, 1, 1), size=4),
        ]
        result = plan_retention(artifacts, hourly=0, daily=0, weekly=0, monthly=0, latest=0)
        self.assertNotIn("p", result["prune"])
        self.assertEqual(result["keep"], ["p"])

    def test_protected_artifacts_are_never_pruned(self) -> None:
        artifacts = [
            art("n1", utc(2024, 1, 5), size=1),
            art("p1", utc(2023, 6, 1), size=2, pinned=True),
            art("n2", utc(2024, 1, 4), size=4),
            art("n3", utc(2024, 1, 3), size=8),
        ]
        result = plan_retention(artifacts, latest=2, daily=1)
        self.assertEqual(result["protected"], ["n1", "n2", "p1"])
        self.assertTrue(set(result["protected"]).isdisjoint(result["prune"]))
        self.assertEqual(result["prune"], ["n3"])
        self.assertEqual(result["reclaimed_bytes"], 8)

    def test_pinned_defaults_to_false(self) -> None:
        result = plan_retention([art("a", utc(2024, 1, 1)), art("b", utc(2023, 1, 1))])
        self.assertEqual(result["keep"], ["a"])
        self.assertEqual(result["protected"], ["a"])

    def test_pinned_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", utc(2024, 1, 1), pinned="yes")])


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_are_sum_of_pruned_sizes(self) -> None:
        result = plan_retention(SAME_DAY, hourly=2)
        self.assertEqual(result["reclaimed_bytes"], 2 + 8)
        self.assertEqual(result["kept_bytes"], 1 + 4)

    def test_kept_and_reclaimed_cover_total(self) -> None:
        result = plan_retention(SAME_DAY, hourly=1, latest=0)
        self.assertEqual(result["kept_bytes"] + result["reclaimed_bytes"], 15)
        self.assertEqual(result["keep"], ["b"])

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], hourly=3),
            {
                "keep": [],
                "prune": [],
                "protected": [],
                "kept_bytes": 0,
                "reclaimed_bytes": 0,
            },
        )


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(SAME_DAY, daily=-1)

    def test_bool_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(SAME_DAY, hourly=True)

    def test_float_latest_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(SAME_DAY, latest=1.0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", utc(2024, 1, 1), size=-1)])

    def test_duplicate_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", utc(2024, 1, 1)), art("a", utc(2024, 1, 2))])

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", utc(2024, 1, 1))])

    def test_non_mapping_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["build-1"])

    def test_string_artifacts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("build")


if __name__ == "__main__":
    unittest.main()
