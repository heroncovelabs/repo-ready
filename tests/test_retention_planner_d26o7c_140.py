import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_140 import Artifact, plan_retention

UTC = timezone.utc


def at(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


A1 = Artifact("a1", at(2024, 3, 10, 12, 30), 100)
A2 = Artifact("a2", at(2024, 3, 10, 12, 10), 200)
A3 = Artifact("a3", at(2024, 3, 10, 9, 0), 300)
A4 = Artifact("a4", at(2024, 3, 9, 23, 59), 400)
A5 = Artifact("a5", at(2024, 3, 3, 10, 0), 500)
A6 = Artifact("a6", at(2024, 2, 15, 8, 0), 600)
SAMPLE = [A3, A6, A1, A5, A2, A4]


class TestGfsBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        plan = plan_retention(SAMPLE, hourly=2, min_latest=0)
        self.assertEqual(plan.keep, ("a1", "a3"))
        self.assertEqual(plan.prune, ("a2", "a4", "a5", "a6"))
        self.assertEqual(plan.reclaimed_bytes, 200 + 400 + 500 + 600)
        self.assertEqual(plan.reasons, {"a1": ("hourly",), "a3": ("hourly",)})

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        plan = plan_retention(SAMPLE, daily=2, min_latest=0)
        self.assertEqual(plan.keep, ("a1", "a4"))
        self.assertEqual(plan.prune, ("a2", "a3", "a5", "a6"))
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 500 + 600)

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-03 (Sunday) belongs to ISO week 9; 2024-03-10 to week 10.
        plan = plan_retention(SAMPLE, weekly=2, min_latest=0)
        self.assertEqual(plan.keep, ("a1", "a5"))
        self.assertEqual(plan.prune, ("a2", "a3", "a4", "a6"))
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 400 + 600)
        self.assertEqual(plan.reasons["a5"], ("weekly",))

    def test_monthly_keeps_newest_per_month(self) -> None:
        plan = plan_retention(SAMPLE, monthly=2, min_latest=0)
        self.assertEqual(plan.keep, ("a1", "a6"))
        self.assertEqual(plan.prune, ("a2", "a3", "a4", "a5"))
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 400 + 500)

    def test_bucket_count_larger_than_history_keeps_everything_once(self) -> None:
        plan = plan_retention(SAMPLE, hourly=50, daily=50, weekly=50, monthly=50, min_latest=0)
        # a2 shares its hour, day, ISO week and month with a1, the newest artifact.
        self.assertEqual(plan.keep, ("a1", "a3", "a4", "a5", "a6"))
        self.assertEqual(plan.prune, ("a2",))
        self.assertEqual(plan.reclaimed_bytes, 200)

    def test_day_boundary_uses_utc_midnight(self) -> None:
        late = Artifact("late", at(2024, 3, 10, 23, 59), 1)
        early = Artifact("early", at(2024, 3, 11, 0, 0), 2)
        plan = plan_retention([late, early], daily=1, min_latest=0)
        self.assertEqual(plan.keep, ("early",))
        self.assertEqual(plan.prune, ("late",))
        self.assertEqual(plan.reclaimed_bytes, 1)

    def test_hour_boundary_splits_hourly_buckets(self) -> None:
        before = Artifact("before", at(2024, 3, 10, 12, 59), 1)
        after = Artifact("after", at(2024, 3, 10, 13, 0), 2)
        plan = plan_retention([before, after], hourly=2, min_latest=0)
        self.assertEqual(plan.keep, ("after", "before"))
        self.assertEqual(plan.prune, ())
        plan = plan_retention([before, after], hourly=1, min_latest=0)
        self.assertEqual(plan.keep, ("after",))
        self.assertEqual(plan.prune, ("before",))
        self.assertEqual(plan.reclaimed_bytes, 1)

    def test_month_boundary_uses_utc_month(self) -> None:
        end_feb = Artifact("end-feb", at(2024, 2, 29, 23, 59), 1)
        start_mar = Artifact("start-mar", at(2024, 3, 1, 0, 0), 2)
        plan = plan_retention([end_feb, start_mar], monthly=2, min_latest=0)
        self.assertEqual(plan.keep, ("start-mar", "end-feb"))
        plan = plan_retention([end_feb, start_mar], monthly=1, min_latest=0)
        self.assertEqual(plan.keep, ("start-mar",))
        self.assertEqual(plan.reclaimed_bytes, 1)

    def test_iso_week_boundary_sunday_belongs_to_previous_week(self) -> None:
        # 2024-03-03 is a Sunday (ISO week 9); 2024-03-04 is Monday (ISO week 10).
        sunday = Artifact("sunday", at(2024, 3, 3, 23, 0), 1)
        monday = Artifact("monday", at(2024, 3, 4, 0, 0), 2)
        plan = plan_retention([sunday, monday], weekly=2, min_latest=0)
        self.assertEqual(plan.keep, ("monday", "sunday"))
        plan = plan_retention([sunday, monday], weekly=1, min_latest=0)
        self.assertEqual(plan.keep, ("monday",))
        self.assertEqual(plan.prune, ("sunday",))

    def test_timezone_offsets_are_normalised_to_utc(self) -> None:
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        offset = Artifact(
            "offset", datetime(2024, 3, 10, 1, 30, tzinfo=timezone(timedelta(hours=2))), 10
        )
        utc_same_hour = Artifact("utc", at(2024, 3, 9, 23, 0), 20)
        plan = plan_retention([offset, utc_same_hour], hourly=1, daily=1, min_latest=0)
        self.assertEqual(plan.keep, ("offset",))
        self.assertEqual(plan.prune, ("utc",))
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2024, 3, 10, 12, 0), 1)


class TestSafetyFloorAndPins(unittest.TestCase):
    def test_zero_counts_keep_only_latest_by_default(self) -> None:
        plan = plan_retention(SAMPLE)
        self.assertEqual(plan.keep, ("a1",))
        self.assertEqual(plan.prune, ("a2", "a3", "a4", "a5", "a6"))
        self.assertEqual(plan.reasons, {"a1": ("latest",)})
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 400 + 500 + 600)

    def test_min_latest_floor_protects_newest_n(self) -> None:
        plan = plan_retention(SAMPLE, min_latest=3)
        self.assertEqual(plan.keep, ("a1", "a2", "a3"))
        self.assertEqual(plan.reclaimed_bytes, 400 + 500 + 600)

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        pinned = Artifact("a6", at(2024, 2, 15, 8, 0), 600, pinned=True)
        plan = plan_retention([A1, A5, pinned], min_latest=0)
        self.assertEqual(plan.keep, ("a6",))
        self.assertEqual(plan.prune, ("a1", "a5"))
        self.assertEqual(plan.reasons, {"a6": ("pinned",)})
        self.assertEqual(plan.reclaimed_bytes, 100 + 500)

    def test_pinned_artifact_is_never_pruned_and_reasons_stack(self) -> None:
        pinned = Artifact("a1", at(2024, 3, 10, 12, 30), 100, pinned=True)
        plan = plan_retention([pinned, A2, A3], hourly=1, min_latest=1)
        # hourly=1 keeps only the newest hour (12:xx), which is a1 itself.
        self.assertEqual(plan.keep, ("a1",))
        self.assertEqual(plan.prune, ("a2", "a3"))
        self.assertEqual(plan.reasons["a1"], ("latest", "pinned", "hourly"))
        self.assertNotIn("a1", plan.prune)

    def test_latest_and_pinned_artifacts_are_never_pruned(self) -> None:
        pinned = Artifact("a4", at(2024, 3, 9, 23, 59), 400, pinned=True)
        plan = plan_retention([A1, A2, A3, pinned, A5, A6], min_latest=2)
        self.assertEqual(plan.keep, ("a1", "a2", "a4"))
        self.assertEqual(plan.prune, ("a3", "a5", "a6"))
        self.assertEqual(plan.reclaimed_bytes, 300 + 500 + 600)


class TestReclaimAndValidation(unittest.TestCase):
    def test_empty_input_is_an_empty_plan(self) -> None:
        plan = plan_retention([], hourly=3, daily=3)
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.reasons, {})

    def test_keep_and_prune_partition_all_artifacts(self) -> None:
        # monthly=1 covers only March 2024, so February's a6 is pruned.
        plan = plan_retention(SAMPLE, daily=1, monthly=1, min_latest=1)
        self.assertEqual(plan.keep, ("a1",))
        self.assertEqual(plan.prune, ("a2", "a3", "a4", "a5", "a6"))
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 400 + 500 + 600)

    def test_zero_size_artifact_reclaims_nothing(self) -> None:
        plan = plan_retention([A1, Artifact("empty", at(2024, 1, 1), 0)], min_latest=1)
        self.assertEqual(plan.prune, ("empty",))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(SAMPLE, hourly=-1)
        with self.assertRaises(ValueError):
            plan_retention(SAMPLE, min_latest=-1)

    def test_non_int_count_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(SAMPLE, daily=True)
        with self.assertRaises(TypeError):
            plan_retention(SAMPLE, weekly=1.5)

    def test_duplicate_names_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([A1, Artifact("a1", at(2024, 1, 1), 1)])

    def test_invalid_artifact_fields_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("", at(2024, 1, 1), 1)
        with self.assertRaises(ValueError):
            Artifact("neg", at(2024, 1, 1), -5)
        with self.assertRaises(TypeError):
            Artifact("str-size", at(2024, 1, 1), "10")
        with self.assertRaises(TypeError):
            Artifact("bool-size", at(2024, 1, 1), True)
        with self.assertRaises(TypeError):
            Artifact("bad-pin", at(2024, 1, 1), 1, pinned="yes")

    def test_non_artifact_items_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a1"])
        with self.assertRaises(TypeError):
            plan_retention("a1")


if __name__ == "__main__":
    unittest.main()
