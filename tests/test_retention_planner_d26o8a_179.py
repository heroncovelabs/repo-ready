from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_179 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool | None = None) -> dict:
    record = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        record["pinned"] = pinned
    return record


class TestRetentionPlanner(unittest.TestCase):
    def test_empty_input_yields_empty_plan(self) -> None:
        plan = plan_retention([], daily=3)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], [])
        self.assertEqual(plan["reclaimed_bytes"], 0)
        self.assertEqual(plan["kept_bytes"], 0)
        self.assertEqual(plan["reasons"], {})

    def test_zero_counts_keep_only_latest_floor(self) -> None:
        arts = [art("a", BASE, 5), art("b", BASE - timedelta(days=1), 7)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], ["b"])
        self.assertEqual(plan["reclaimed_bytes"], 7)
        self.assertEqual(plan["kept_bytes"], 5)
        self.assertEqual(plan["reasons"], {"a": ["latest"]})

    def test_min_latest_floor_protects_even_with_zero_counts(self) -> None:
        arts = [art(f"n{i}", BASE - timedelta(days=i), 1) for i in range(4)]
        plan = plan_retention(arts, min_latest=3)
        self.assertEqual(plan["keep"], ["n0", "n1", "n2"])
        self.assertEqual(plan["prune"], ["n3"])
        self.assertEqual(plan["reclaimed_bytes"], 1)

    def test_pinned_artifacts_are_never_pruned(self) -> None:
        arts = [
            art("new", BASE, 1),
            art("old-pin", BASE - timedelta(days=400), 100, pinned=True),
            art("old", BASE - timedelta(days=401), 50),
        ]
        plan = plan_retention(arts, min_latest=1)
        self.assertEqual(plan["keep"], ["new", "old-pin"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reasons"]["old-pin"], ["pinned"])
        self.assertEqual(plan["reclaimed_bytes"], 50)

    def test_pinned_defaults_to_false(self) -> None:
        arts = [art("a", BASE, 1), art("b", BASE - timedelta(days=9), 2)]
        plan = plan_retention(arts)
        self.assertNotIn("b", plan["keep"])

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        arts = [
            art("d1-late", datetime(2024, 3, 15, 23, 30, tzinfo=UTC), 1),
            art("d1-early", datetime(2024, 3, 15, 1, 0, tzinfo=UTC), 2),
            art("d2", datetime(2024, 3, 14, 10, 0, tzinfo=UTC), 4),
            art("d3", datetime(2024, 3, 13, 10, 0, tzinfo=UTC), 8),
        ]
        plan = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["d1-late", "d2"])
        self.assertEqual(plan["prune"], ["d1-early", "d3"])
        self.assertEqual(plan["reclaimed_bytes"], 10)

    def test_hourly_bucket_boundary(self) -> None:
        arts = [
            art("h10:59", datetime(2024, 3, 15, 10, 59, tzinfo=UTC), 1),
            art("h10:00", datetime(2024, 3, 15, 10, 0, tzinfo=UTC), 1),
            art("h09:59", datetime(2024, 3, 15, 9, 59, tzinfo=UTC), 1),
        ]
        plan = plan_retention(arts, hourly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["h10:59", "h09:59"])
        self.assertEqual(plan["prune"], ["h10:00"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-10 (Sunday) belongs to ISO week 10; 2024-03-11 starts week 11.
        arts = [
            art("mon11", datetime(2024, 3, 11, 0, 5, tzinfo=UTC), 1),
            art("sun10", datetime(2024, 3, 10, 23, 55, tzinfo=UTC), 1),
            art("sun3", datetime(2024, 3, 3, 12, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(arts, weekly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["mon11", "sun10"])
        self.assertEqual(plan["prune"], ["sun3"])

    def test_monthly_bucket_boundary_and_year_rollover(self) -> None:
        arts = [
            art("jan1", datetime(2025, 1, 1, 0, 0, tzinfo=UTC), 1),
            art("dec31", datetime(2024, 12, 31, 23, 59, tzinfo=UTC), 1),
            art("dec1", datetime(2024, 12, 1, 0, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(arts, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["jan1", "dec31"])
        self.assertEqual(plan["prune"], ["dec1"])

    def test_timezone_aware_non_utc_is_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at UTC+2 is 23:30 UTC on the previous day.
        arts = [
            art("late", datetime(2024, 3, 15, 0, 30, tzinfo=UTC), 1),
            art("shifted", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two), 1),
        ]
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["late"])
        self.assertEqual(plan["prune"], ["shifted"])

    def test_byte_reclamation_totals(self) -> None:
        arts = [
            art("a", BASE, 100),
            art("b", BASE - timedelta(hours=1), 200),
            art("c", BASE - timedelta(days=30), 400),
        ]
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["reclaimed_bytes"], 600)
        self.assertEqual(plan["kept_bytes"], 100)

    def test_protected_artifacts_never_marked_for_deletion(self) -> None:
        arts = [art(f"n{i}", BASE - timedelta(days=i * 40), 1, pinned=(i % 3 == 0)) for i in range(9)]
        plan = plan_retention(arts, hourly=0, daily=0, weekly=0, monthly=1, min_latest=2)
        pinned = {record["name"] for record in arts if record["pinned"]}
        floor = {"n0", "n1"}
        self.assertFalse(pinned & set(plan["prune"]))
        self.assertFalse(floor & set(plan["prune"]))
        self.assertEqual(set(plan["keep"]) | set(plan["prune"]), {record["name"] for record in arts})
        self.assertEqual(set(plan["keep"]) & set(plan["prune"]), set())
        self.assertEqual(plan["kept_bytes"] + plan["reclaimed_bytes"], 9)


class TestRetentionValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_non_datetime_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "created_at": "2024-01-01", "size_bytes": 1}])

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([{"name": "a", "created_at": BASE}])

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", BASE)])

    def test_duplicate_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(days=1))])

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, -1)])

    def test_non_integer_size_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, 1.5)])

    def test_non_boolean_pinned_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, 1, pinned="yes")])

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)

    def test_non_integer_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], weekly=True)

    def test_non_sequence_artifacts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("abc")

    def test_non_mapping_artifact_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a"])


if __name__ == "__main__":
    unittest.main()
