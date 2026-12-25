import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_040 import plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


# Timeline (all UTC):
#   a1 2024-03-10 12:00  size 100   (ISO week 10, March)
#   a2 2024-03-10 11:30  size 200   (hour 11, same day as a1)
#   a3 2024-03-10 10:00  size 300   (hour 10)
#   a4 2024-03-09 09:00  size 400   (ISO week 10, same week as a1)
#   a5 2024-03-03 09:00  size 500   (ISO week 9, March)
#   a6 2024-02-15 00:00  size 600   (ISO week 7, February)
A1 = art("a1", datetime(2024, 3, 10, 12, 0, tzinfo=UTC), 100)
A2 = art("a2", datetime(2024, 3, 10, 11, 30, tzinfo=UTC), 200)
A3 = art("a3", datetime(2024, 3, 10, 10, 0, tzinfo=UTC), 300)
A4 = art("a4", datetime(2024, 3, 9, 9, 0, tzinfo=UTC), 400)
A5 = art("a5", datetime(2024, 3, 3, 9, 0, tzinfo=UTC), 500)
A6 = art("a6", datetime(2024, 2, 15, 0, 0, tzinfo=UTC), 600)
TIMELINE = [A1, A2, A3, A4, A5, A6]


def pinned(artifact: dict) -> dict:
    return {**artifact, "pinned": True}


class TestBucketRules(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        plan = plan_retention(TIMELINE, hourly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a1", "a2"])
        self.assertEqual(plan["prune"], ["a3", "a4", "a5", "a6"])
        self.assertEqual(plan["reasons"], {"a1": ["hourly"], "a2": ["hourly"]})

    def test_daily_keeps_newest_per_day(self) -> None:
        plan = plan_retention(TIMELINE, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a1", "a4"])
        self.assertEqual(plan["prune"], ["a2", "a3", "a5", "a6"])

    def test_weekly_keeps_newest_per_iso_week(self) -> None:
        plan = plan_retention(TIMELINE, weekly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a1", "a5"])
        self.assertEqual(plan["prune"], ["a2", "a3", "a4", "a6"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        plan = plan_retention(TIMELINE, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a1", "a6"])
        self.assertEqual(plan["prune"], ["a2", "a3", "a4", "a5"])

    def test_zero_counts_prune_everything_without_floor(self) -> None:
        plan = plan_retention(TIMELINE, min_latest=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a1", "a2", "a3", "a4", "a5", "a6"])
        self.assertEqual(plan["reclaimed_bytes"], 2100)
        self.assertEqual(plan["kept_bytes"], 0)

    def test_count_larger_than_available_buckets_keeps_all_buckets(self) -> None:
        plan = plan_retention(TIMELINE, monthly=10, min_latest=0)
        self.assertEqual(plan["keep"], ["a1", "a6"])

    def test_rules_combine_and_reasons_are_sorted(self) -> None:
        plan = plan_retention(TIMELINE, hourly=1, daily=2, monthly=1, min_latest=1)
        # monthly=1 covers only March, so a6 (February) is pruned.
        self.assertEqual(plan["keep"], ["a1", "a4"])
        self.assertEqual(plan["prune"], ["a2", "a3", "a5", "a6"])
        self.assertEqual(plan["reasons"]["a1"], ["daily", "hourly", "latest", "monthly"])
        self.assertEqual(plan["reasons"]["a4"], ["daily"])

    def test_output_is_independent_of_input_order(self) -> None:
        expected = plan_retention(TIMELINE, hourly=2, daily=2, weekly=2, monthly=2, min_latest=1)
        shuffled = list(TIMELINE)
        random.Random(3).shuffle(shuffled)
        self.assertEqual(
            plan_retention(shuffled, hourly=2, daily=2, weekly=2, monthly=2, min_latest=1),
            expected,
        )


class TestTimezoneAndBoundaries(unittest.TestCase):
    def test_midnight_utc_boundary_starts_new_day(self) -> None:
        before = art("before", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC))
        after = art("after", datetime(2024, 3, 11, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([before, after], daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["after"])
        self.assertEqual(plan["prune"], ["before"])

    def test_offset_timestamp_is_bucketed_by_utc_day(self) -> None:
        # 2024-03-10 20:00 at UTC-05:00 is 2024-03-11 01:00 UTC.
        offset = art(
            "offset", datetime(2024, 3, 10, 20, 0, tzinfo=timezone(timedelta(hours=-5)))
        )
        utc_later = art("utc", datetime(2024, 3, 11, 0, 30, tzinfo=UTC))
        plan = plan_retention([offset, utc_later], daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["offset"])
        self.assertEqual(plan["prune"], ["utc"])

    def test_offset_timestamp_orders_by_instant(self) -> None:
        # 2024-03-10 23:00 at UTC+02:00 is 21:00 UTC, older than 22:00 UTC.
        early_local = art(
            "plus2", datetime(2024, 3, 10, 23, 0, tzinfo=timezone(timedelta(hours=2)))
        )
        late_utc = art("utc", datetime(2024, 3, 10, 22, 0, tzinfo=UTC))
        plan = plan_retention([early_local, late_utc], hourly=1, min_latest=0)
        self.assertEqual(plan["keep"], ["utc"])
        self.assertEqual(plan["prune"], ["plus2"])

    def test_iso_week_boundary_across_year_end(self) -> None:
        # 2024-12-30 and 2025-01-01 are both in ISO week 1 of 2025.
        dec30 = art("dec30", datetime(2024, 12, 30, 12, 0, tzinfo=UTC))
        jan01 = art("jan01", datetime(2025, 1, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([dec30, jan01], weekly=1, min_latest=0)
        self.assertEqual(plan["keep"], ["jan01"])
        self.assertEqual(plan["prune"], ["dec30"])

    def test_month_boundary_splits_monthly_buckets(self) -> None:
        jan = art("jan", datetime(2024, 1, 31, 23, 0, tzinfo=UTC))
        feb = art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([jan, feb], monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["feb", "jan"])
        plan = plan_retention([jan, feb], monthly=1, min_latest=0)
        self.assertEqual(plan["keep"], ["feb"])


class TestPinsAndFloor(unittest.TestCase):
    def test_pinned_artifact_survives_zero_counts(self) -> None:
        plan = plan_retention([A1, pinned(A6)], min_latest=0)
        self.assertEqual(plan["keep"], ["a6"])
        self.assertEqual(plan["prune"], ["a1"])
        self.assertEqual(plan["reasons"], {"a6": ["pinned"]})

    def test_pinned_artifact_is_never_pruned(self) -> None:
        artifacts = [pinned(a) if a["name"] in ("a3", "a6") else a for a in TIMELINE]
        plan = plan_retention(artifacts, hourly=1, daily=1, weekly=1, monthly=1, min_latest=1)
        self.assertNotIn("a3", plan["prune"])
        self.assertNotIn("a6", plan["prune"])
        self.assertIn("a3", plan["keep"])
        self.assertIn("a6", plan["keep"])

    def test_pinned_flag_defaults_to_false(self) -> None:
        plan = plan_retention([A1, A6], min_latest=0)
        self.assertEqual(plan["keep"], [])

    def test_min_latest_floor_with_zero_counts(self) -> None:
        plan = plan_retention(TIMELINE, min_latest=2)
        self.assertEqual(plan["keep"], ["a1", "a2"])
        self.assertEqual(plan["reasons"], {"a1": ["latest"], "a2": ["latest"]})
        self.assertEqual(plan["prune"], ["a3", "a4", "a5", "a6"])

    def test_min_latest_default_keeps_newest(self) -> None:
        plan = plan_retention(TIMELINE)
        self.assertEqual(plan["keep"], ["a1"])

    def test_min_latest_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(TIMELINE, min_latest=50)
        self.assertEqual(plan["keep"], [a["name"] for a in TIMELINE])
        self.assertEqual(plan["prune"], [])

    def test_empty_input_gives_empty_plan(self) -> None:
        self.assertEqual(
            plan_retention([], hourly=3, min_latest=2),
            {"keep": [], "prune": [], "reasons": {}, "reclaimed_bytes": 0, "kept_bytes": 0},
        )


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_and_kept_bytes_add_up(self) -> None:
        plan = plan_retention(TIMELINE, hourly=2, daily=2, min_latest=0)
        # keep a1 (100), a2 (200), a4 (400); prune a3, a5, a6.
        self.assertEqual(plan["keep"], ["a1", "a2", "a4"])
        self.assertEqual(plan["kept_bytes"], 700)
        self.assertEqual(plan["reclaimed_bytes"], 300 + 500 + 600)
        total = sum(a["size_bytes"] for a in TIMELINE)
        self.assertEqual(plan["kept_bytes"] + plan["reclaimed_bytes"], total)

    def test_pinned_bytes_are_not_reclaimed(self) -> None:
        plan = plan_retention([A1, pinned(A6)], min_latest=0)
        self.assertEqual(plan["reclaimed_bytes"], 100)
        self.assertEqual(plan["kept_bytes"], 600)

    def test_no_pinned_artifact_is_ever_marked_for_deletion(self) -> None:
        artifacts = [pinned(a) if a["name"] in ("a2", "a5") else a for a in TIMELINE]
        plan = plan_retention(artifacts, min_latest=0)
        self.assertEqual(set(plan["prune"]) & {"a2", "a5"}, set())
        self.assertEqual(plan["reclaimed_bytes"], 100 + 300 + 400 + 600)

    def test_zero_sized_artifacts_reclaim_nothing(self) -> None:
        plan = plan_retention([art("empty", datetime(2024, 1, 1, tzinfo=UTC), 0)], min_latest=0)
        self.assertEqual(plan["prune"], ["empty"])
        self.assertEqual(plan["reclaimed_bytes"], 0)


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2024, 1, 1))])

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("x", "2024-01-01T00:00:00Z")])

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2024, 1, 1, tzinfo=UTC), -1)])

    def test_rejects_non_int_size(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("x", datetime(2024, 1, 1, tzinfo=UTC), 1.5)])

    def test_rejects_blank_name(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", datetime(2024, 1, 1, tzinfo=UTC))])

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([A1, art("a1", datetime(2024, 1, 1, tzinfo=UTC))])

    def test_rejects_non_bool_pinned(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{**A1, "pinned": "yes"}])

    def test_rejects_non_mapping_artifact(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a1"])

    def test_rejects_string_as_artifacts(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("a1")

    def test_rejects_negative_counts(self) -> None:
        for kwargs in ({"hourly": -1}, {"daily": -1}, {"weekly": -1}, {"monthly": -1}, {"min_latest": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    plan_retention(TIMELINE, **kwargs)

    def test_rejects_non_int_counts(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(TIMELINE, hourly=True)
        with self.assertRaises(TypeError):
            plan_retention(TIMELINE, daily=1.0)


if __name__ == "__main__":
    unittest.main()
